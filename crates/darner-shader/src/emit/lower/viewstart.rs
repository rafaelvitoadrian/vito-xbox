//! The host's widened raw descriptors share the original buffer. Keep the
//! prefix outside the console view and use its logical extent for bounds.

use super::{Attr, Bin, Lower, RootType, Source, Tag, V, pred};
use crate::emit::shader::{SLOT_STRIDES, SLOT_STRIDES_COUNT, SLOT_TABLE_STRIDES, VIEW_START_MASK, VIEW_START_OUTSIDE, VIEW_START_SHIFT, raw_views, view_heap_limit, view_start_remainder};

pub(super) struct ViewSlot {
    srv: u8,
    index: V,
    physical: V,
    twin: bool,
    props: (u32, u32),
    per_lane: bool,
}

impl Lower<'_> {
    pub(super) fn source_heap_handle(
        &mut self, src: &Source, index: V, sampler: bool, per_lane: bool, props: (u32, u32),
        mark_key: Option<super::MarkKey>,
    ) -> V {
        let (physical, twin) = self.raw_twin(src, index, sampler, props);
        let h = self.heap_handle_noted(physical, sampler, per_lane, props, twin, mark_key);
        if !sampler && props.0 & 0xff == 11 && view_start_remainder() {
            let root = if src.leaves().iter().any(|leaf| {
                let (Source::Loaded { load, .. } | Source::Fetched { load, .. }) = leaf else {
                    return false;
                };
                self.scalar.get(load).and_then(|a| self.x.native.layout.get(a.param))
                    .is_some_and(|p| p.root == RootType::ResourceHeap)
            }) { SLOT_STRIDES } else { SLOT_TABLE_STRIDES };
            let slot = if twin {
                let first = self.s.m.i32(raw_views() - 1);
                self.s.m.bin(self.cur, Bin::And, physical, first)
            } else {
                self.clamp_view_slot(index)
            };
            self.view_slots.insert(h, ViewSlot { srv: root, index: slot, physical, twin, props, per_lane });
        }
        h
    }

    pub(super) fn clamp_view_slot(&mut self, slot: V) -> V {
        let limit = match view_heap_limit() {
            0 => SLOT_STRIDES_COUNT - 1,
            limit => limit.min(SLOT_STRIDES_COUNT - 1),
        };
        let last = self.s.m.i32(limit);
        let v = self.s.op(self.cur, "binary.i32", Attr::ReadNone, self.s.t.i32, 40, &[slot, last]);
        self.s.m.tag(v, Tag::Clamp);
        v
    }

    pub(super) fn load_slot_word(&mut self, srv: u8, slot: V) -> V {
        let c = self.cur;
        let two = self.s.m.i32(2);
        let byte = self.s.m.bin(c, Bin::Shl, slot, two);
        let h = self.s.root_srv_handle(srv);
        let (u, mask, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i8(1), self.s.m.i32(4));
        let r = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, self.s.t.res_ret, 139, &[h, byte, u, mask, align]);
        if view_start_remainder() {
            self.s.m.tag(r, Tag::ViewMetadata);
        }
        let f = self.s.m.extract(c, r, 0);
        self.as_int(f)
    }

    fn view_bias(&mut self, h: V, src: &Source) -> Option<V> {
        let &ViewSlot { srv, index, .. } = self.view_slots.get(&h)?;
        let cached = match src {
            Source::Loaded { load, first } if srv == SLOT_STRIDES => {
                self.strides.get(&(self.cur, *load, *first)).copied()
            }
            _ => None,
        };
        let word = cached.unwrap_or_else(|| self.load_slot_word(srv, index));
        let c = self.cur;
        let (mask, shift) = (self.s.m.i32(VIEW_START_MASK), self.s.m.i32(VIEW_START_SHIFT));
        let part = self.s.m.bin(c, Bin::And, word, mask);
        Some(self.s.m.bin(c, Bin::LShr, part, shift))
    }

    fn logical_bytes(&mut self, bytes: V, bias: V) -> V {
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let logical = self.s.m.bin(c, Bin::Sub, bytes, bias);
        let contains_prefix = self.s.m.cmp(c, pred::IUGE, bytes, bias);
        self.s.m.select(c, contains_prefix, logical, zero)
    }

    pub(in crate::emit) fn view_size_without_prefix(&mut self, h: V, src: &Source, bytes: V) -> V {
        self.view_bias(h, src).map_or(bytes, |bias| self.logical_bytes(bytes, bias))
    }

    pub(super) fn view_bounds(&mut self, h: V, src: &Source) -> Option<(V, V)> {
        if let Some(&bounds) = self.view_bounds.get(&h) {
            return Some(bounds);
        }
        let bias = self.view_bias(h, src)?;
        if view_end_bound() {
            // (the host view ends where the console's does: no size is read; the second value is unused)
            let unused = self.s.m.i32(0);
            self.view_bounds.insert(h, (bias, unused));
            return Some((bias, unused));
        }
        let &ViewSlot { physical, twin, props, per_lane, .. } = self.view_slots.get(&h)?;
        // AMD drivers can crash when size and accesses share a uniform heap handle.
        let query = if per_lane { h } else { self.size_heap_handle(physical, props, twin) };
        let i32t = self.s.t.i32;
        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let mip = self.s.m.undef(i32t);
        let dims = self.s.op(self.cur, "getDimensions", Attr::ReadOnly, dims, 72, &[query, mip]);
        self.s.m.tag(dims, Tag::ViewMetadata);
        let bytes = self.s.m.extract(self.cur, dims, 0);
        let logical = self.logical_bytes(bytes, bias);
        self.view_bounds.insert(h, (bias, logical));
        Some((bias, logical))
    }

    /// Clamp invalid accesses outside the host descriptor. Check the size
    /// before subtracting it, and keep the original address when bias is zero.
    pub(super) fn view_byte(&mut self, bounds: Option<(V, V)>, addr: V, delta: u32, size: u32) -> V {
        let c = self.cur;
        let delta_word = self.s.m.i32(delta);
        let byte = if delta == 0 { addr } else { self.s.m.bin(c, Bin::Add, addr, delta_word) };
        let Some((bias, logical)) = bounds else { return byte };
        if view_end_bound() {
            // `DARNER_VIEW_END_BOUND`: the card's own bound check of the view, which ends where the
            // console's does; the minimum keeps an address past the last 16 bytes of 4 GiB from
            // wrapping into the prefix (it stays past any view, as `VIEW_START_OUTSIDE` does).
            let low = self.s.m.int_k(byte).is_some_and(|(_, k)| (k as u32) < VIEW_START_OUTSIDE);
            let kept = if low {
                byte
            } else {
                let outside = self.s.m.i32(VIEW_START_OUTSIDE);
                self.s.op(c, "binary.i32", Attr::ReadNone, self.s.t.i32, 40, &[byte, outside])
            };
            return self.s.m.bin(c, Bin::Add, kept, bias);
        }
        let zero = self.s.m.i32(0);
        let width = self.s.m.i32(delta + size);
        let long_enough = self.s.m.cmp(c, pred::IUGE, logical, width);
        let last = self.s.m.bin(c, Bin::Sub, logical, width);
        let inside = self.s.m.cmp(c, pred::IULE, addr, last);
        let valid = self.s.m.bin(c, Bin::And, long_enough, inside);
        let shifted = self.s.m.bin(c, Bin::Add, byte, bias);
        let outside = self.s.m.i32(VIEW_START_OUTSIDE);
        let checked = self.s.m.select(c, valid, shifted, outside);
        let has_bias = self.s.m.cmp(c, pred::NE, bias, zero);
        self.s.m.select(c, has_bias, checked, byte)
    }

    pub(super) fn buffer_byte(&mut self, h: V, src: &Source, addr: V, size: u32) -> V {
        let bounds = self.view_bounds(h, src);
        self.view_byte(bounds, addr, 0, size)
    }
}

/// `DARNER_VIEW_END_BOUND=1` (off): a raw view whose console start lies inside 16 bytes is made
/// from the 16-byte boundary below it to the console view's end (`darner_gpu`'s
/// `descriptor::host::viewstart::window`), so an access past the console view's end is past
/// the host view's too and the card's own bound check gives 0: an access is moved by the
/// prefix and nothing else, with no size read and no compare. Differs from the checked form
/// only for an access that lies partly past the end (the card's rule instead of all zeros).
pub(in crate::emit) fn view_end_bound() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DARNER_VIEW_END_BOUND").is_some_and(|v| v == "1"))
}
