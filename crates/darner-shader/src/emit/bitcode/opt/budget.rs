//! `DARNER_LICM_BUDGET=<n>` (unset: off, the module as before): a register budget for the
//! values loops read from before them.
//!
//! [`super::LICM`] takes every pure invariant out of a loop. What that costs on an NVIDIA card
//! was measured (`cbank-20261207`): a constant buffer read taken out costs no register (the
//! driver reads it again in the loop), arithmetic and compares on such reads do (one register
//! each for the whole loop: about 200 dwords of them left 12 warps on an SM, more spilled), and
//! a first-lane read of a value costs one too. The heaviest lighting program
//! (`776d835da5ffa646`) read 423 values in its main loop, about 200 of them arithmetic on
//! constants.
//!
//! With the switch:
//! - before the other passes, a first-lane read (`waveReadLaneFirst`) of a value made of
//!   constant buffer reads and constants alone gives that value: every lane holds it already
//!   (the console's `v_readfirstlane_b32` of a vector register it filled from scalars; 21 in
//!   the main loop of `776d835da5ffa646`);
//! - after them, per loop, innermost first, the values defined before the loop and read in it
//!   are counted in dwords, a value free that is a constant buffer read at an index the driver
//!   knows (through any handle), a bitcast or a field of one, or a handle made of constants;
//!   while more than `n` remain, the cheapest arithmetic on constants alone (at most
//!   [`MAX_HEIGHT`] instructions tall above the reads) is made again in each block of the loop
//!   that reads it, right before its first reader there, and the block reads the new value.
//!   Cheapest: fewest instructions made again, weighted by how deep in inner loops the readers
//!   are, then fewest readers. Only arithmetic, casts, compares, selects, fields and the
//!   `dx.op` arithmetic calls are made again; never a read of memory, a wave operation or
//!   anything with an effect. A value defined before the loop dominates its readers, so its
//!   copy computes the same at each of them.
//!
//! `n` large (say `100000`): the first-lane reads alone. `<n>:<h>`: arithmetic up to `h`
//! instructions tall is made again (1-8; 2 without). Keyed by the shader cache.

use std::collections::{BTreeMap, HashMap};

use super::super::{Cast, Inst, Module, Op, Term, Ty, TypeDef, V, for_each_operand, successors};
use super::{Effect, Tree, dominates, map_operands};

/// See the module: the budget in dwords, or `None` (unset) for no change.
pub(crate) fn licm_budget() -> Option<u32> {
    #[cfg(test)]
    if let Some(b) = TEST_LICM_BUDGET.get() {
        return b;
    }
    static N: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("DARNER_LICM_BUDGET")
            .ok()
            .and_then(|v| v.split(':').next().and_then(|n| n.trim().parse().ok()))
    })
}

/// `DARNER_LICM_BUDGET=<n>:<h>`: arithmetic up to `h` instructions tall is made again (1-8;
/// [`MAX_HEIGHT`] without).
fn max_height() -> u8 {
    static H: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *H.get_or_init(|| {
        std::env::var("DARNER_LICM_BUDGET")
            .ok()
            .and_then(|v| v.split_once(':').and_then(|(_, h)| h.trim().parse().ok()))
            .map_or(MAX_HEIGHT, |h: u8| h.clamp(1, 8))
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`licm_budget`], for its thread only.
    pub(crate) static TEST_LICM_BUDGET: std::cell::Cell<Option<Option<u32>>> = const { std::cell::Cell::new(None) };
}

/// `DARNER_LICM_BUDGET_WHY=1`: a line per loop on stderr (what it reads from before it, what
/// was made again). Changes nothing in the module.
pub(super) fn why() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DARNER_LICM_BUDGET_WHY").is_some_and(|v| v == "1"))
}

/// The tallest expression made again in a loop, in instructions above its free reads, unless
/// the switch says (`<n>:<h>`).
pub(crate) const MAX_HEIGHT: u8 = 2;

/// What a value defined before a loop costs the loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    /// Nothing: a constant buffer read (or a bitcast, field or handle of reads), which the
    /// driver reads again where it is used.
    Free,
    /// A register for the loop, but arithmetic on free values alone, this many
    /// instructions tall: it can be made again in the loop.
    Again(u8),
    /// A register for the loop.
    Costly,
}

/// A natural loop: its header, its blocks, and how many blocks it has.
struct Loop {
    header: usize,
    blocks: Vec<bool>,
    size: usize,
}

/// What [`Module::budget_sink`] did, for the tests and `DARNER_LICM_BUDGET_WHY`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Sunk {
    /// Values made again in loops (once per loop).
    pub values: usize,
    /// Instructions those copies took.
    pub copies: usize,
}

impl Module {
    fn name_of_call(&self, i: u32) -> Option<&str> {
        match &self.insts[i as usize].op {
            Op::Call(f, _) => {
                let name = self.funcs[*f as usize].name.as_str();
                Some(name.strip_prefix("dx.op.").unwrap_or(name))
            }
            _ => None,
        }
    }

    /// Per instruction: whether its value is made of constant buffer reads and constants
    /// alone (the same in every lane of every wave).
    fn constant_only(&self, effects: &[Effect]) -> Vec<bool> {
        let n = self.insts.len();
        // 0 not known, 1 being looked at, 2 no, 3 yes
        let mut state = vec![0u8; n];
        for root in 0..n as u32 {
            if state[root as usize] != 0 {
                continue;
            }
            let mut stack = vec![(root, false)];
            while let Some((i, done)) = stack.pop() {
                let iu = i as usize;
                if done {
                    let mut yes = self.constant_only_kind(effects, i);
                    for_each_operand(&self.insts[iu].op, |v| match v {
                        V::Const(_) | V::Global(_) => {}
                        V::Func(_) => yes = false,
                        V::Inst(o) => yes &= state[o as usize] == 3,
                    });
                    state[iu] = if yes { 3 } else { 2 };
                    continue;
                }
                if state[iu] != 0 {
                    continue;
                }
                if !self.constant_only_kind(effects, i) {
                    state[iu] = 2;
                    continue;
                }
                state[iu] = 1;
                stack.push((i, true));
                for_each_operand(&self.insts[iu].op, |v| {
                    if let V::Inst(o) = v
                        && state[o as usize] == 0
                    {
                        stack.push((o, false));
                    }
                });
            }
        }
        state.into_iter().map(|s| s == 3).collect()
    }

    /// Whether `i` is of a kind that gives a constant from constant operands.
    fn constant_only_kind(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => true,
            Op::Call(f, _) => {
                let name = self.name_of_call(i).unwrap_or("");
                name.starts_with("cbufferLoadLegacy")
                    || name.starts_with("createHandle")
                    || name.starts_with("annotateHandle")
                    || (effects[*f as usize] == Effect::Pure
                        && Self::is_speculatable_pure_call(name))
            }
            _ => false,
        }
    }

    /// Per instruction: its [`Class`] for a loop that reads it.
    fn classes(&self, effects: &[Effect]) -> Vec<Class> {
        let tallest = max_height();
        let n = self.insts.len();
        let alike = self.constant_only(effects);
        let mut class: Vec<Option<Class>> = vec![None; n];
        for root in 0..n as u32 {
            if class[root as usize].is_some() {
                continue;
            }
            let mut stack = vec![(root, false)];
            while let Some((i, done)) = stack.pop() {
                let iu = i as usize;
                if class[iu].is_some() {
                    continue;
                }
                let mut operands = Vec::new();
                for_each_operand(&self.insts[iu].op, |v| operands.push(v));
                if !done {
                    let pending: Vec<u32> = operands
                        .iter()
                        .filter_map(|v| match v {
                            V::Inst(o) if class[*o as usize].is_none() && *o != i => Some(*o),
                            _ => None,
                        })
                        .collect();
                    // Phis are costly whatever they join: their operands need no look.
                    if !pending.is_empty() && !matches!(self.insts[iu].op, Op::Phi(_)) {
                        stack.push((i, true));
                        stack.extend(pending.into_iter().map(|o| (o, false)));
                        continue;
                    }
                }
                class[iu] = Some(self.class_of(effects, i, &operands, &class, &alike, tallest));
            }
        }
        class
            .into_iter()
            .map(|c| c.unwrap_or(Class::Costly))
            .collect()
    }

    fn class_of(
        &self,
        effects: &[Effect],
        i: u32,
        operands: &[V],
        class: &[Option<Class>],
        alike: &[bool],
        tallest: u8,
    ) -> Class {
        let of = |v: &V| match v {
            V::Const(_) => Some(Class::Free),
            V::Inst(o) => Some(class[*o as usize].unwrap_or(Class::Costly)),
            _ => None,
        };
        let all_free = |skip_first: bool| {
            operands
                .iter()
                .skip(usize::from(skip_first))
                .all(|v| of(v) == Some(Class::Free))
        };
        let op = &self.insts[i as usize].op;
        // Free: what the driver reads again where it is used.
        let free = match op {
            Op::Cast(Cast::Bitcast, _) | Op::Extract(..) => all_free(false),
            Op::Gep(_, base, _) => {
                matches!(base, V::Global(_))
                    && operands.iter().skip(1).all(|v| of(v) == Some(Class::Free))
                    || all_free(false)
            }
            // A row at an index the driver knows (whatever handle it is read through: a handle
            // made of constants is the same for the whole run, and the bench's heap rows,
            // read through one, took no register), and a handle made of constants.
            Op::Call(_, args) => {
                let name = self.name_of_call(i).unwrap_or("");
                if name.starts_with("cbufferLoadLegacy") {
                    args.get(2).is_some_and(|ix| of(ix) == Some(Class::Free))
                } else {
                    (name.starts_with("createHandle") || name.starts_with("annotateHandle"))
                        && alike[i as usize]
                }
            }
            _ => false,
        };
        if free {
            return Class::Free;
        }
        let again = match op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, _) => {
                effects[*f as usize] == Effect::Pure
                    && Self::is_speculatable_pure_call(self.name_of_call(i).unwrap_or(""))
            }
            _ => false,
        };
        if !again {
            return Class::Costly;
        }
        let mut height = 0u8;
        for v in operands {
            match of(v) {
                Some(Class::Free) => {}
                Some(Class::Again(h)) if h < tallest => height = height.max(h),
                _ => return Class::Costly,
            }
        }
        Class::Again(height + 1)
    }

    /// Registers of 32 bits a value of type `ty` takes.
    fn dwords(&self, ty: Ty) -> u32 {
        match &self.types[ty.0 as usize] {
            TypeDef::Void | TypeDef::Func(..) => 0,
            TypeDef::Int(bits) => bits.div_ceil(32).max(1),
            TypeDef::Float | TypeDef::Ptr(..) => 1,
            TypeDef::Double => 2,
            TypeDef::Struct(_, fields) => fields.iter().map(|&f| self.dwords(f)).sum(),
            TypeDef::Array(n, t) => n * self.dwords(*t),
        }
    }

    /// The natural loops, innermost first (as [`Module::licm`] finds them).
    fn natural_loops(&self, tree: &Tree) -> Vec<Loop> {
        let mut latches: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if dominates(&tree.idom, s, b) {
                    latches.entry(s).or_default().push(b);
                }
            }
        }
        let mut loops = Vec::new();
        for (header, ls) in latches {
            if header == 0 {
                continue;
            }
            let mut blocks = vec![false; self.blocks.len()];
            blocks[header] = true;
            let mut work = Vec::new();
            for l in ls {
                if !blocks[l] {
                    blocks[l] = true;
                    work.push(l);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !blocks[p] {
                        blocks[p] = true;
                        work.push(p);
                    }
                }
            }
            let size = blocks.iter().filter(|&&x| x).count();
            loops.push(Loop {
                header,
                blocks,
                size,
            });
        }
        loops.sort_by_key(|l| (l.size, l.header));
        loops
    }

    /// A first-lane read of a value every lane holds alike gives that value (before the other
    /// passes, so that a bitcast there and back folds and the value can leave the loop).
    pub(crate) fn drop_uniform_first_lanes(&mut self) -> usize {
        let effects = &self.effects();
        let alike = self.constant_only(effects);
        let reached = self.reached();
        let mut map: HashMap<u32, V> = HashMap::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let Op::Call(_, args) = &self.insts[i as usize].op else {
                    continue;
                };
                if !self
                    .name_of_call(i)
                    .is_some_and(|n| n.starts_with("waveReadLaneFirst"))
                    || args.len() != 2
                {
                    continue;
                }
                let x = args[1];
                let same = match x {
                    V::Const(_) => true,
                    V::Inst(o) => alike[o as usize],
                    _ => false,
                };
                if same && self.type_of(x) == self.insts[i as usize].ty {
                    map.insert(i, x);
                }
            }
        }
        if map.is_empty() {
            return 0;
        }
        let resolve = |mut v: V| {
            while let V::Inst(i) = v
                && let Some(&to) = map.get(&i)
            {
                v = to;
            }
            v
        };
        for blk in &mut self.blocks {
            blk.body.retain(|i| !map.contains_key(i));
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(c), t, f));
            }
        }
        for inst in &mut self.insts {
            map_operands(&mut inst.op, resolve);
        }
        map.len()
    }

    /// See the module: the loops' reads from before them brought within `budget` dwords where
    /// arithmetic on constants can be made again.
    pub(crate) fn budget_sink(&mut self, budget: u32) -> Sunk {
        let mut sunk = Sunk::default();
        if self.blocks.is_empty() {
            return sunk;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let loops = self.natural_loops(&tree);
        if loops.is_empty() {
            return sunk;
        }
        let mut class = self.classes(&effects);
        let mut depth = vec![0u32; self.blocks.len()];
        for l in &loops {
            for (b, &inside) in l.blocks.iter().enumerate() {
                depth[b] += u32::from(inside);
            }
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }
        for l in &loops {
            let inside = |b: usize| b < l.blocks.len() && l.blocks[b];
            let before = |v: V, def_block: &[usize]| match v {
                V::Inst(x) => {
                    let d = def_block.get(x as usize).copied().unwrap_or(usize::MAX);
                    (d != usize::MAX && !inside(d)).then_some(x)
                }
                _ => None,
            };
            // The values from before the loop it reads, with the blocks that read them.
            let mut reads: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
            for &b in &tree.order {
                for &p in &self.blocks[b].phis {
                    if let Op::Phi(inc) = &self.insts[p as usize].op {
                        for &(v, from) in inc {
                            if inside(from)
                                && let Some(x) = before(v, &def_block)
                            {
                                reads.entry(x).or_default().push(from);
                            }
                        }
                    }
                }
                if !inside(b) {
                    continue;
                }
                for &i in &self.blocks[b].body {
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        if let Some(x) = before(v, &def_block) {
                            reads.entry(x).or_default().push(b);
                        }
                    });
                }
                if let Some(Term::CondBr(c, ..)) = self.blocks[b].term
                    && let Some(x) = before(c, &def_block)
                {
                    reads.entry(x).or_default().push(b);
                }
            }

            let mut costly: u32 = reads
                .keys()
                .filter(|&&x| class[x as usize] != Class::Free)
                .map(|&x| self.dwords(self.insts[x as usize].ty))
                .sum();
            let was = costly;
            let mut candidates: Vec<(u64, usize, u32)> = Vec::new();
            if costly > budget {
                for (&x, blocks) in &reads {
                    if !matches!(class[x as usize], Class::Again(_)) {
                        continue;
                    }
                    let mut bs = blocks.clone();
                    bs.sort_unstable();
                    bs.dedup();
                    let nodes = self.again_nodes(x, &class) as u64;
                    let weight: u64 = bs
                        .iter()
                        .map(|&b| 4u64.pow(depth[b].saturating_sub(depth[l.header]).min(3)))
                        .sum();
                    candidates.push((nodes * weight, blocks.len(), x));
                }
                candidates.sort_unstable();
            }
            let mut values = 0;
            let mut copies = 0;
            for &(_, _, x) in &candidates {
                if costly <= budget {
                    break;
                }
                let mut bs = reads[&x].clone();
                bs.sort_unstable();
                bs.dedup();
                for b in bs {
                    copies += self.make_again(x, b, &class, &mut def_block);
                }
                class.resize(self.insts.len(), Class::Costly);
                costly -= self.dwords(self.insts[x as usize].ty);
                values += 1;
            }
            sunk.values += values;
            sunk.copies += copies;
            if why() && was > 0 {
                let mut by: BTreeMap<&str, (u32, u32)> = BTreeMap::new();
                for &x in reads.keys() {
                    let k = match (&self.insts[x as usize].op, class[x as usize]) {
                        (_, Class::Free) => "free",
                        (Op::Cmp(..) | Op::Select(..), Class::Again(_)) => "cmp/select again",
                        (_, Class::Again(_)) => "math again",
                        (Op::Phi(_), _) => "phi",
                        (Op::Cmp(..) | Op::Select(..), _) => "cmp/select",
                        (Op::Bin(..) | Op::Cast(..), _) => "math",
                        (Op::Call(..), _)
                            if self.name_of_call(x).is_some_and(|n| n.starts_with("wave")) =>
                        {
                            "wave"
                        }
                        (Op::Call(..), _)
                            if effects
                                .get(self.call_func(x))
                                .is_some_and(|e| *e == Effect::Pure) =>
                        {
                            "pure call"
                        }
                        (Op::Call(..), _) => "memory",
                        _ => "other",
                    };
                    let e = by.entry(k).or_default();
                    e.0 += 1;
                    e.1 += self.dwords(self.insts[x as usize].ty);
                }
                let by: Vec<String> = by
                    .iter()
                    .map(|(k, (n, d))| format!("{k} {n}/{d}"))
                    .collect();
                eprintln!(
                    "licm budget {budget}: loop at block {} ({} blocks, depth {}): reads {} values from before it (values/dwords: {}); costly {was} -> {costly} dwords, {values} made again ({copies} instructions)",
                    l.header,
                    l.size,
                    depth[l.header],
                    reads.len(),
                    by.join(", ")
                );
            }
        }
        sunk
    }

    fn call_func(&self, i: u32) -> usize {
        match &self.insts[i as usize].op {
            Op::Call(f, _) => *f as usize,
            _ => usize::MAX,
        }
    }

    /// Instructions a copy of `x` takes (its [`Class::Again`] operands too, each once).
    fn again_nodes(&self, x: u32, class: &[Class]) -> usize {
        let mut seen = vec![x];
        let mut k = 0;
        while k < seen.len() {
            let i = seen[k];
            for_each_operand(&self.insts[i as usize].op, |v| {
                if let V::Inst(o) = v
                    && matches!(class[o as usize], Class::Again(_))
                    && !seen.contains(&o)
                {
                    seen.push(o);
                }
            });
            k += 1;
        }
        seen.len()
    }

    /// Makes `x` again in block `b` before its first reader there, and has `b`'s readers
    /// (its body, its branch, the phis of its successors for the edges out of it) read the
    /// copy. Returns the instructions added.
    fn make_again(
        &mut self,
        x: u32,
        b: usize,
        class: &[Class],
        def_block: &mut Vec<usize>,
    ) -> usize {
        let reads_x = |op: &Op| {
            let mut yes = false;
            for_each_operand(op, |v| yes |= v == V::Inst(x));
            yes
        };
        let at = self.blocks[b]
            .body
            .iter()
            .position(|&i| reads_x(&self.insts[i as usize].op))
            .unwrap_or(self.blocks[b].body.len());
        let mut made: HashMap<u32, u32> = HashMap::new();
        let mut order = Vec::new();
        let copy = self.copy_of(x, class, &mut made, &mut order);
        let n = order.len();
        self.blocks[b].body.splice(at..at, order.iter().copied());
        def_block.resize(self.insts.len(), usize::MAX);
        for &i in &order {
            def_block[i as usize] = b;
        }
        let to = |v: V| if v == V::Inst(x) { V::Inst(copy) } else { v };
        for k in at + n..self.blocks[b].body.len() {
            let i = self.blocks[b].body[k] as usize;
            map_operands(&mut self.insts[i].op, to);
        }
        if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term
            && c == V::Inst(x)
        {
            self.blocks[b].term = Some(Term::CondBr(V::Inst(copy), t, f));
        }
        for s in successors(self.blocks[b].term).to_vec() {
            for k in 0..self.blocks[s].phis.len() {
                let p = self.blocks[s].phis[k] as usize;
                if let Op::Phi(inc) = &mut self.insts[p].op {
                    for (v, from) in inc.iter_mut() {
                        if *from == b && *v == V::Inst(x) {
                            *v = V::Inst(copy);
                        }
                    }
                }
            }
        }
        n
    }

    /// A copy of `x` and of its [`Class::Again`] operands (free ones are read where they are),
    /// in `order` operands first.
    fn copy_of(
        &mut self,
        x: u32,
        class: &[Class],
        made: &mut HashMap<u32, u32>,
        order: &mut Vec<u32>,
    ) -> u32 {
        if let Some(&c) = made.get(&x) {
            return c;
        }
        let mut op = self.insts[x as usize].op.clone();
        let mut operands = Vec::new();
        for_each_operand(&op, |v| {
            if let V::Inst(o) = v
                && matches!(class.get(o as usize), Some(Class::Again(_)))
            {
                operands.push(o);
            }
        });
        for o in operands {
            self.copy_of(o, class, made, order);
        }
        map_operands(&mut op, |v| match v {
            V::Inst(o) => made.get(&o).map_or(v, |&c| V::Inst(c)),
            _ => v,
        });
        let ty = self.insts[x as usize].ty;
        let c = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        made.insert(x, c);
        order.push(c);
        c
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Attr, Bin, pred};
    use super::super::{DEAD, MODULE};
    use super::*;

    struct Kit {
        m: Module,
        entry: usize,
        head: usize,
        /// Four rows of a constant buffer, as floats.
        rows: Vec<V>,
        /// A value of the lane (an input).
        lane: V,
    }

    /// `main`: four constant rows read in the entry, `width` sums of products of them (two
    /// tall), a select on a compare of them, a first-lane read of a difference of them; a loop
    /// over a lane's input count adds them all up; the sum is stored after it.
    fn build(width: usize) -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let handle_t = m.named_struct("dx.types.Handle", vec![i32t]);
        let cbret = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let cb_ty = m.func_ty(cbret, vec![i32t, handle_t, i32t]);
        m.ptr(cb_ty);
        let cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cb_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let h_ty = m.func_ty(handle_t, vec![i32t, i32t]);
        m.ptr(h_ty);
        let mk_handle = m.function(
            "dx.op.createHandleFromHeap",
            h_ty,
            Some(Attr::ReadNone),
            false,
        );
        let two_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(two_ty);
        let input = m.function("dx.op.loadInput.i32", two_ty, Some(Attr::ReadNone), false);
        let first = m.function(
            "dx.op.waveReadLaneFirst.i32",
            two_ty,
            Some(Attr::NoUnwind),
            false,
        );
        let st_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(st_ty);
        let store = m.function("dx.op.bufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let entry = m.new_block();
        let (k0, k1, k59, k118) = (m.i32(0), m.i32(1), m.i32(59), m.i32(118));
        let h = m.call(entry, mk_handle, vec![k59, k0]);
        let mut rows = Vec::new();
        for r in 0..4 {
            let kr = m.i32(r);
            let row = m.call(entry, cb, vec![k59, h, kr]);
            let x = m.extract(entry, row, 0);
            rows.push(m.cast(entry, Cast::Bitcast, x, f32t));
        }
        let lane = m.call(entry, input, vec![k0, k0]);
        let mut made = Vec::new();
        for w in 0..width {
            let p = m.bin(entry, Bin::Mul, rows[w % 4], rows[(w + 1) % 4]);
            made.push(m.bin(entry, Bin::Add, p, rows[(w + 2) % 4]));
        }
        let less = m.cmp(entry, pred::OLT, rows[0], rows[1]);
        let pick = m.select(entry, less, rows[2], rows[3]);
        let sub = m.bin(entry, Bin::Sub, rows[0], rows[1]);
        let sub_i = m.cast(entry, Cast::Bitcast, sub, i32t);
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(entry, Term::Br(head));
        let idx = m.phi(head, i32t);
        let acc = m.phi(head, f32t);
        let mut a = acc;
        for &s in &made {
            a = m.bin(head, Bin::Add, a, s);
        }
        a = m.bin(head, Bin::Add, a, pick);
        let fl = m.call(head, first, vec![k118, sub_i]);
        let fl_f = m.cast(head, Cast::Bitcast, fl, f32t);
        a = m.bin(head, Bin::Add, a, fl_f);
        let next = m.bin(head, Bin::Add, idx, k1);
        let more = m.cmp(head, pred::IULT, next, lane);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(idx, vec![(k0, entry), (next, head)]);
        let zero = m.f32(0);
        m.set_phi(acc, vec![(zero, entry), (a, head)]);
        let out = m.cast(exit, Cast::Bitcast, a, i32t);
        m.call(exit, store, vec![k0, out]);
        m.terminate(exit, Term::Ret);
        Kit {
            m,
            entry,
            head,
            rows,
            lane,
        }
    }

    fn with_budget<R>(b: Option<u32>, f: impl FnOnce() -> R) -> R {
        let old = TEST_LICM_BUDGET.replace(Some(b));
        let r = f();
        TEST_LICM_BUDGET.set(old);
        r
    }

    fn calls(m: &Module, b: usize, name: &str) -> usize {
        m.blocks[b]
            .body
            .iter()
            .filter(|&&i| m.name_of_call(i).is_some_and(|n| n.starts_with(name)))
            .count()
    }

    /// Arithmetic, compares and selects in block `b`.
    fn arith(m: &Module, b: usize) -> usize {
        let alu = |i: &u32| {
            matches!(
                m.insts[*i as usize].op,
                Op::Bin(..) | Op::Cmp(..) | Op::Select(..)
            )
        };
        m.blocks[b].body.iter().filter(|i| alu(i)).count()
    }

    /// The module optimised as the translation does with `budget`, and what the sink did
    /// (the same steps by hand, which must give the same module).
    fn run(width: usize, budget: Option<u32>) -> (Kit, Sunk) {
        let mut k = build(width);
        with_budget(budget, || k.m.optimise(MODULE));
        let mut p = build(width);
        let sunk = match budget {
            Some(b) => {
                p.m.drop_uniform_first_lanes();
                with_budget(None, || p.m.optimise(MODULE & !DEAD));
                let sunk = p.m.budget_sink(b);
                p.m.optimise(DEAD);
                sunk
            }
            None => {
                with_budget(None, || p.m.optimise(MODULE));
                Sunk::default()
            }
        };
        assert_eq!(
            k.m.write(),
            p.m.write(),
            "the steps by hand give the same module"
        );
        (k, sunk)
    }

    #[test]
    fn licm_budget_unset_changes_nothing() {
        let (k, _) = run(4, None);
        assert_eq!(
            calls(&k.m, k.head, "waveReadLaneFirst"),
            1,
            "unset: the first-lane read stays"
        );
        // 4 sums, the select's, the difference's, the counter's; the compare
        assert_eq!(arith(&k.m, k.head), 4 + 3 + 1);
    }

    #[test]
    fn licm_budget_large_drops_first_lanes_only() {
        let (k, sunk) = run(4, Some(100_000));
        assert_eq!(
            calls(&k.m, k.head, "waveReadLaneFirst"),
            0,
            "a first-lane read of constants gives them"
        );
        assert_eq!(sunk.values, 0, "within the budget nothing is made again");
        assert_eq!(arith(&k.m, k.head), 4 + 3 + 1);
    }

    #[test]
    fn licm_budget_makes_the_cheapest_again_until_within() {
        // Read in the loop from before it: 4 sums (two tall), the select (on a compare: two
        // tall), the difference (one tall: the first-lane read went, and the bitcast there and
        // back with it), the input (cannot be made again): 7 dwords; the rows are free.
        let (k7, s7) = run(4, Some(7));
        assert_eq!(s7, Sunk::default(), "within the budget nothing moves");
        let base = arith(&k7.m, k7.head);
        let (k6, s6) = run(4, Some(6));
        assert_eq!(
            s6,
            Sunk {
                values: 1,
                copies: 1
            },
            "one over: the cheapest, the difference"
        );
        assert_eq!(arith(&k6.m, k6.head), base + 1);
        let (k0, s0) = run(4, Some(0));
        assert_eq!(
            s0.values, 6,
            "every value of arithmetic on constants, not the input"
        );
        assert_eq!(s0.copies, 4 * 2 + 2 + 1);
        assert_eq!(arith(&k0.m, k0.head), base + s0.copies);
        // What the loop still reads from before it: the rows (free) and the input.
        for &i in &k0.m.blocks[k0.head].body {
            for_each_operand(&k0.m.insts[i as usize].op, |v| {
                if let V::Inst(o) = v
                    && k0.m.blocks[k0.entry].body.contains(&o)
                {
                    assert!(
                        k0.rows.contains(&v) || v == k0.lane,
                        "the loop reads {:?}",
                        k0.m.insts[o as usize].op
                    );
                }
            });
        }
    }

    #[test]
    fn licm_budget_classes() {
        let k = build(1);
        let effects = k.m.effects();
        let class = k.m.classes(&effects);
        let of = |v: V| match v {
            V::Inst(i) => class[i as usize],
            _ => unreachable!(),
        };
        assert_eq!(of(k.lane), Class::Costly, "an input is not made again");
        for &r in &k.rows {
            assert_eq!(of(r), Class::Free, "a bitcast of a constant row is free");
        }
        let wave = k.m.blocks[k.head]
            .body
            .iter()
            .copied()
            .find(|&i| k.m.name_of_call(i).is_some_and(|n| n.starts_with("wave")));
        assert_eq!(
            wave.map(|i| class[i as usize]),
            Some(Class::Costly),
            "a wave operation is never made again"
        );
    }
}
