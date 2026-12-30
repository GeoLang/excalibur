use super::block::Src;
use super::t1::{CodedBlock, PassPoint};
use crate::decode::ht::{MEL_EXP, tuned};
use crate::decode::ht_tables::{VLC0, VLC1};

#[derive(Clone, Copy)]
struct Codeword(u16);

impl Codeword {
    const fn new(bits: u8, length: u8, known_exponents: u8) -> Codeword {
        assert!(bits < 1 << 7 && length < 1 << 3 && known_exponents < 1 << 4);
        Codeword(bits as u16 | (length as u16) << 7 | (known_exponents as u16) << 10)
    }

    #[inline(always)]
    fn bits(self) -> u32 {
        u32::from(self.0 & 0x7F)
    }

    #[inline(always)]
    fn length(self) -> u32 {
        u32::from(self.0 >> 7 & 7)
    }

    #[inline(always)]
    const fn known_exponents(self) -> u8 {
        (self.0 >> 10) as u8
    }
}

type Codewords = [Codeword; 2048];

static FIRST_ROW_CODEWORDS: Codewords = codewords(&VLC0);
static LATER_ROW_CODEWORDS: Codewords = codewords(&VLC1);

const fn codewords(source: &[[u8; 7]]) -> Codewords {
    let mut table = [Codeword::new(0, 0, 0); 2048];
    let mut i = 0;
    while i < source.len() {
        let [context, significant, has_offset, known, ones, bits, length] = source[i];
        let row = (context as usize) << 8 | (significant as usize) << 4;
        let mut largest = 0;
        while largest < 16 {
            let slot = row | largest as usize;
            let fits = match has_offset {
                0 => largest == 0,
                _ => largest != 0 && largest & !significant == 0 && largest & known == ones,
            };
            // codewords that give more exponents leave fewer magnitude bits to write
            if fits && known.count_ones() >= table[slot].known_exponents().count_ones() {
                table[slot] = Codeword::new(bits, length, known);
            }
            largest += 1;
        }
        i += 1;
    }
    table
}

#[derive(Clone, Copy)]
struct OffsetCode {
    prefix: u32,
    prefix_length: u8,
    suffix: u32,
    suffix_length: u8,
    extension: u32,
    extension_length: u8,
}

const fn offset_code(offset: u8) -> OffsetCode {
    let offset = offset as u32;
    let (prefix, prefix_length, suffix, suffix_length) = match offset {
        0 => (0, 0, 0, 0),
        1 => (1, 1, 0, 0),
        2 => (2, 2, 0, 0),
        3 | 4 => (4, 3, offset - 3, 1),
        5..=32 => (0, 3, offset - 5, 5),
        _ => (0, 3, 28 + (offset - 33) % 4, 5),
    };
    let (extension, extension_length) = match offset {
        0..=32 => (0, 0),
        _ => ((offset - 33) / 4, 4),
    };
    OffsetCode {
        prefix,
        prefix_length,
        suffix,
        suffix_length,
        extension,
        extension_length,
    }
}

#[derive(Clone, Copy)]
struct OffsetPairCode {
    bits: u32,
    length: u8,
}

const fn joined<const PARTS: usize>(parts: [(u32, u8); PARTS]) -> OffsetPairCode {
    let (mut bits, mut length, mut i) = (0, 0, 0);
    while i < PARTS {
        bits |= parts[i].0 << length;
        length += parts[i].1;
        i += 1;
    }
    OffsetPairCode { bits, length }
}

const fn offset_pair_code(first: u8, second: u8) -> OffsetPairCode {
    let (a, b) = (offset_code(first), offset_code(second));
    joined([
        (a.prefix, a.prefix_length),
        (b.prefix, b.prefix_length),
        (a.suffix, a.suffix_length),
        (b.suffix, b.suffix_length),
        (a.extension, a.extension_length),
        (b.extension, b.extension_length),
    ])
}

static OFFSET_PAIR_CODES: [[OffsetPairCode; 32]; 32] = {
    let mut table = [[offset_pair_code(0, 0); 32]; 32];
    let mut i = 0;
    while i < 32 * 32 {
        table[i / 32][i % 32] = offset_pair_code((i / 32) as u8, (i % 32) as u8);
        i += 1;
    }
    table
};

const MEL_RUN_STARTS: [u8; MEL_EXP.len()] = {
    let mut starts = [0; MEL_EXP.len()];
    let mut state = 1;
    while state < MEL_EXP.len() {
        starts[state] = starts[state - 1] + (1 << MEL_EXP[state - 1]);
        state += 1;
    }
    starts
};

#[derive(Clone, Copy)]
struct MelStep {
    bits: u32,
    next_position: u8,
    length: u8,
}

const MEL_STEPS: [[MelStep; 2]; 128] = {
    let none = MelStep {
        next_position: 0,
        bits: 0,
        length: 0,
    };
    let mut steps = [[none; 2]; 128];
    let last = MEL_EXP.len() - 1;
    let mut state = 0;
    while state <= last {
        let lower = if state == 0 { 0 } else { state - 1 };
        let higher = if state == last { last } else { state + 1 };
        let mut run = 0;
        while run < 1 << MEL_EXP[state] {
            let position = MEL_RUN_STARTS[state] + run;
            let is_full = run + 1 == 1 << MEL_EXP[state];
            let quiet = MelStep {
                next_position: if is_full {
                    MEL_RUN_STARTS[higher]
                } else {
                    position + 1
                },
                bits: is_full as u32,
                length: is_full as u8,
            };
            let happened = MelStep {
                next_position: MEL_RUN_STARTS[lower],
                bits: run as u32,
                length: MEL_EXP[state] as u8 + 1,
            };
            steps[position as usize] = [quiet, happened];
            run += 1;
        }
        state += 1;
    }
    steps
};

#[derive(Clone, Copy)]
struct PackedMelStep(u32);

impl PackedMelStep {
    const fn new(step: MelStep) -> PackedMelStep {
        assert!(step.bits < 1 << 20 && step.length < 1 << 5 && step.next_position < 1 << 7);
        PackedMelStep(step.bits | (step.length as u32) << 20 | (step.next_position as u32) << 25)
    }

    #[inline(always)]
    fn bits(self) -> u64 {
        u64::from(self.0 & 0xF_FFFF)
    }

    #[inline(always)]
    fn length(self) -> u32 {
        self.0 >> 20 & 0x1F
    }

    #[inline(always)]
    fn next_position(self) -> usize {
        (self.0 >> 25) as usize
    }
}

static MEL_FOUR_EVENT_STEPS: [[PackedMelStep; 16]; 128] = {
    let mut steps = [[PackedMelStep(0); 16]; 128];
    let mut i = 0;
    while i < 16 * 128 {
        let (mut joined, mut event) = (MEL_STEPS[i / 16][i % 2], 1);
        while event < 4 {
            let step = MEL_STEPS[joined.next_position as usize][(i % 16) >> event & 1];
            joined = MelStep {
                bits: joined.bits << step.length | step.bits,
                next_position: step.next_position,
                length: joined.length + step.length,
            };
            event += 1;
        }
        steps[i / 16][i % 16] = PackedMelStep::new(joined);
        i += 1;
    }
    steps
};

struct MelWriter {
    bytes: Vec<u8>,
    partial: u64,
    partial_bits: u32,
    position: usize,
    events: u64,
    event_count: u32,
}

impl MelWriter {
    fn new() -> MelWriter {
        MelWriter {
            bytes: Vec::with_capacity(192),
            partial: 0,
            partial_bits: 0,
            position: 0,
            events: 0,
            event_count: 0,
        }
    }

    #[inline(always)]
    fn add_events(&mut self, happened: u32, count: u32) {
        self.events |= u64::from(happened) << self.event_count;
        self.event_count += count;
        if self.event_count >= 32 {
            self.encode_events();
        }
    }

    #[inline(always)]
    fn add_significance(&mut self, codeword_index: u16) {
        let is_coded = codeword_index < 1 << 8;
        self.add_events(
            u32::from(is_coded && codeword_index != 0),
            u32::from(is_coded),
        );
    }

    fn encode_events(&mut self) {
        let mut position = self.position;
        for _ in 0..self.event_count / 4 {
            let events = (self.events & 0xF) as usize;
            let step = MEL_FOUR_EVENT_STEPS[position & 127][events];
            position = step.next_position();
            self.events >>= 4;
            self.put(step.bits(), step.length());
        }
        self.position = position;
        self.event_count %= 4;
    }

    #[inline(always)]
    fn put(&mut self, bits: u64, length: u32) {
        self.partial = self.partial << length | bits;
        self.partial_bits += length;
        if self.partial_bits >= 32 {
            self.write_full_bytes();
        }
    }

    fn byte_length(&self) -> u32 {
        match self.bytes.last() {
            Some(0xFF) => 7,
            _ => 8,
        }
    }

    fn write_full_bytes(&mut self) {
        while self.partial_bits >= self.byte_length() {
            self.partial_bits -= self.byte_length();
            self.bytes.push((self.partial >> self.partial_bits) as u8);
            self.partial &= (1 << self.partial_bits) - 1;
        }
    }

    fn finish(&mut self) {
        self.encode_events();
        for event in 0..self.event_count {
            let step = MEL_STEPS[self.position][(self.events >> event & 1) as usize];
            self.position = step.next_position.into();
            self.put(step.bits.into(), step.length.into());
        }
        if !MEL_RUN_STARTS.contains(&(self.position as u8)) {
            self.put(1, 1);
        }
        self.write_full_bytes();
    }
}

#[inline(always)]
fn later_row_offsets(_: &mut MelWriter, [first, second]: [u8; 2]) -> OffsetPairCode {
    if first.max(second) < 32 {
        OFFSET_PAIR_CODES[usize::from(first)][usize::from(second)]
    } else {
        offset_pair_code(first, second)
    }
}

#[inline(always)]
fn first_row_offsets(mel: &mut MelWriter, [first, second]: [u8; 2]) -> OffsetPairCode {
    let smaller = first.min(second);
    mel.add_events(u32::from(smaller > 2), u32::from(smaller > 0));
    if first > 2 && second > 2 {
        return later_row_offsets(mel, [first - 2, second - 2]);
    }
    if first > 2 && second > 0 {
        let code = offset_code(first);
        return joined([
            (code.prefix, code.prefix_length),
            (u32::from(second - 1), 1),
            (code.suffix, code.suffix_length),
            (code.extension, code.extension_length),
        ]);
    }
    later_row_offsets(mel, [first, second])
}

struct PendingBits {
    bits: u64,
    count: u32,
}

impl PendingBits {
    #[inline(always)]
    fn fill(&mut self, value: u64, length: u32) -> Option<(u64, u32)> {
        self.bits |= value << self.count;
        let total = self.count + length;
        if total < 64 {
            self.count = total;
            return None;
        }
        let taken = 64 - self.count;
        self.count = 64;
        Some((value.checked_shr(taken).unwrap_or(0), length - taken))
    }

    #[inline(always)]
    fn take_byte(&mut self, length: u32) -> u8 {
        let byte = (self.bits & ((1 << length) - 1)) as u8;
        self.bits >>= length;
        self.count -= length;
        byte
    }

    #[inline(always)]
    fn take_word(&mut self) -> [u8; 8] {
        let word = std::mem::take(&mut self.bits);
        self.count = 0;
        word.to_le_bytes()
    }

    fn mask(&self) -> u8 {
        ((1u32 << self.count) - 1) as u8
    }
}

struct BackwardWriter {
    backward_bytes: Vec<u8>,
    pending: PendingBits,
    is_after_high_byte: bool,
}

impl BackwardWriter {
    fn for_vlc() -> BackwardWriter {
        let mut backward_bytes = Vec::with_capacity(3072);
        backward_bytes.push(0xFF);
        BackwardWriter {
            backward_bytes,
            pending: PendingBits {
                bits: 0xF,
                count: 4,
            },
            is_after_high_byte: true,
        }
    }

    fn for_magnitude_refinement() -> BackwardWriter {
        BackwardWriter {
            backward_bytes: Vec::new(),
            pending: PendingBits { bits: 0, count: 0 },
            is_after_high_byte: true,
        }
    }

    #[inline(always)]
    fn put(&mut self, value: u64, length: u32) {
        let mut rest = self.pending.fill(value, length);
        while let Some((value, length)) = rest {
            self.word();
            rest = self.pending.fill(value, length);
        }
    }

    #[inline(always)]
    fn word(&mut self) {
        const TOP_BITS: u64 = 0x8080_8080_8080_8080;
        let word = self.pending.bits;
        let after_top_bit = word << 8 | u64::from(self.is_after_high_byte) << 7;
        let low_bits_are_set = (word & !TOP_BITS) + 0x0101_0101_0101_0101;
        if after_top_bit & low_bits_are_set & TOP_BITS != 0 {
            self.write_full_bytes();
            return;
        }
        self.backward_bytes
            .extend_from_slice(&self.pending.take_word());
        self.is_after_high_byte = word >> 56 > 0x8F;
    }

    #[inline(always)]
    fn byte(&mut self) {
        let is_stuffed = self.is_after_high_byte && self.pending.bits & 0x7F == 0x7F;
        let byte = self.pending.take_byte(if is_stuffed { 7 } else { 8 });
        self.backward_bytes.push(byte);
        self.is_after_high_byte = byte > 0x8F;
    }

    fn write_full_bytes(&mut self) {
        while self.pending.count >= 8 {
            self.byte();
        }
        if self.is_after_high_byte && self.pending.count == 7 && self.pending.bits == 0x7F {
            self.byte();
        }
    }

    fn last_byte_and_mask(&self) -> [u8; 2] {
        [self.pending.bits as u8, self.pending.mask()]
    }
}

struct ForwardWriter {
    bytes: Vec<u8>,
    pending: PendingBits,
    is_after_ff: bool,
}

impl ForwardWriter {
    fn new(samples: usize) -> ForwardWriter {
        ForwardWriter {
            bytes: Vec::with_capacity(samples),
            pending: PendingBits { bits: 0, count: 0 },
            is_after_ff: false,
        }
    }

    #[inline(always)]
    fn put(&mut self, value: u64, length: u32) {
        let mut rest = self.pending.fill(value, length);
        while let Some((value, length)) = rest {
            self.word();
            rest = self.pending.fill(value, length);
        }
    }

    #[inline(always)]
    fn word(&mut self) {
        let word = self.pending.bits;
        let has_ff =
            (!word).wrapping_sub(0x0101_0101_0101_0101) & word & 0x8080_8080_8080_8080 != 0;
        if self.is_after_ff || has_ff {
            self.write_full_bytes();
            return;
        }
        self.bytes.extend_from_slice(&self.pending.take_word());
    }

    #[inline(always)]
    fn byte_length(&self) -> u32 {
        if self.is_after_ff { 7 } else { 8 }
    }

    #[inline(always)]
    fn byte(&mut self) {
        let byte = self.pending.take_byte(self.byte_length());
        self.bytes.push(byte);
        self.is_after_ff = byte == 0xFF;
    }

    fn write_full_bytes(&mut self) {
        while self.pending.count >= self.byte_length() {
            self.byte();
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.write_full_bytes();
        if self.pending.count > 0 {
            self.pending.bits |= !0 << self.pending.count;
            self.pending.count = self.byte_length();
            self.byte();
        }
        // decoders read 0xFF past the end of these bytes
        if self.is_after_ff {
            self.bytes.pop();
        }
        self.bytes
    }
}

fn append_mel_and_vlc(out: &mut Vec<u8>, mut mel: MelWriter, mut vlc: BackwardWriter) {
    vlc.write_full_bytes();
    mel.finish();
    let free_bits = mel.byte_length() - mel.partial_bits;
    let mel_byte = (mel.partial << free_bits) as u8;
    let mel_mask = (0xFFu32 << free_bits) as u8;
    let [vlc_byte, vlc_mask] = vlc.last_byte_and_mask();
    if mel_mask | vlc_mask != 0 {
        let shared = mel_byte | vlc_byte;
        let is_shared = (shared ^ mel_byte) & mel_mask == 0
            && (shared ^ vlc_byte) & vlc_mask == 0
            && shared != 0xFF
            && vlc.backward_bytes.len() > 1;
        mel.bytes.push(if is_shared { shared } else { mel_byte });
        if !is_shared {
            vlc.backward_bytes.push(vlc_byte);
        }
    }
    let length = mel.bytes.len() + vlc.backward_bytes.len();
    out.extend_from_slice(&mel.bytes);
    out.extend(vlc.backward_bytes.iter().rev());
    let end = out.len();
    out[end - 1] = (length >> 4) as u8;
    out[end - 2] = out[end - 2] & 0xF0 | (length & 0xF) as u8;
}

trait Word: Copy + Default {
    fn magnitude_and_sign(magnitude: Self, is_negative: bool) -> Self;
    fn exponent(magnitude: Self) -> u8;
    fn without_low_planes(self, planes: u32) -> Self;
    fn wide(self) -> u64;
    #[inline(always)]
    fn cleanup<I: Iterator<Item = (Self, bool)>>(
        width: usize,
        height: usize,
        row: impl Fn(usize) -> I,
        plane: u32,
    ) -> Vec<u8> {
        cleanup(width, height, row, plane)
    }
}

impl Word for u16 {
    #[inline(always)]
    fn magnitude_and_sign(magnitude: u16, is_negative: bool) -> u16 {
        if magnitude == 0 {
            return 0;
        }
        (magnitude - 1) << 1 | u16::from(is_negative)
    }

    #[inline(always)]
    fn exponent(magnitude: u16) -> u8 {
        if magnitude == 0 {
            return 0;
        }
        (17 - (magnitude - 1).leading_zeros()) as u8
    }

    #[inline(always)]
    fn without_low_planes(self, planes: u32) -> u16 {
        self >> planes
    }

    #[inline(always)]
    fn wide(self) -> u64 {
        self.into()
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn cleanup<I: Iterator<Item = (u16, bool)>>(
        width: usize,
        height: usize,
        row: impl Fn(usize) -> I,
        plane: u32,
    ) -> Vec<u8> {
        if avx2::is_available() {
            // SAFETY: `is_available` is true only where the processor has these features.
            return unsafe { avx2::cleanup(width, height, row, plane) };
        }
        cleanup(width, height, row, plane)
    }
}

impl Word for u32 {
    #[inline(always)]
    fn magnitude_and_sign(magnitude: u32, is_negative: bool) -> u32 {
        if magnitude == 0 {
            return 0;
        }
        (magnitude - 1) << 1 | u32::from(is_negative)
    }

    #[inline(always)]
    fn exponent(magnitude: u32) -> u8 {
        if magnitude == 0 {
            return 0;
        }
        let below = magnitude - 1;
        // f32 conversions round up to the next power of two unless the second bit is clear
        let unrounded = below & !(below >> 1);
        let float_exponent = (unrounded as i32 as f32).to_bits() >> 23;
        (float_exponent.saturating_sub(126) + 1) as u8
    }

    #[inline(always)]
    fn without_low_planes(self, planes: u32) -> u32 {
        self >> planes
    }

    #[inline(always)]
    fn wide(self) -> u64 {
        self.into()
    }
}

impl Word for u64 {
    #[inline(always)]
    fn magnitude_and_sign(magnitude: u64, is_negative: bool) -> u64 {
        if magnitude == 0 {
            return 0;
        }
        (magnitude - 1) << 1 | u64::from(is_negative)
    }

    #[inline(always)]
    fn exponent(magnitude: u64) -> u8 {
        if magnitude == 0 {
            return 0;
        }
        (65 - (magnitude - 1).leading_zeros()) as u8
    }

    #[inline(always)]
    fn without_low_planes(self, planes: u32) -> u64 {
        self >> planes
    }

    #[inline(always)]
    fn wide(self) -> u64 {
        self
    }
}

struct Row<W> {
    values: Vec<W>,
    exponents: Vec<u8>,
}

impl<W: Word> Row<W> {
    const LEFT_PADDING: usize = 1;
    const RIGHT_PADDING: usize = 3;

    fn new(width: usize) -> Row<W> {
        Row {
            values: vec![W::default(); width.next_multiple_of(2)],
            exponents: vec![0; Self::LEFT_PADDING + width + Self::RIGHT_PADDING],
        }
    }

    #[inline(always)]
    fn fill(&mut self, samples: impl Iterator<Item = (W, bool)>) {
        let slots = self
            .values
            .iter_mut()
            .zip(&mut self.exponents[Self::LEFT_PADDING..]);
        for ((value, exponent), (magnitude, is_negative)) in slots.zip(samples) {
            *value = W::magnitude_and_sign(magnitude, is_negative);
            *exponent = W::exponent(magnitude);
        }
    }

    #[inline(always)]
    fn load<I: Iterator<Item = (W, bool)>>(
        &mut self,
        row: impl Fn(usize) -> I,
        y: usize,
        plane: u32,
    ) {
        self.fill(row(y).map(
            #[inline(always)]
            |(magnitude, is_negative)| (magnitude.without_low_planes(plane), is_negative),
        ));
    }

    fn clear(&mut self) {
        self.values.fill(W::default());
        self.exponents.fill(0);
    }
}

struct Writers {
    mel: MelWriter,
    vlc: BackwardWriter,
    magnitudes: ForwardWriter,
}

struct RowCodes {
    codeword_index: Vec<u16>,
    offset: Vec<u8>,
    known_exponents: Vec<u8>,
}

struct QuadRow {
    significant: Vec<u8>,
    at_largest: Vec<u8>,
    largest: Vec<u8>,
    context: Vec<u8>,
    bound: Vec<u8>,
    largest_above: Vec<u8>,
    codes: RowCodes,
}

impl QuadRow {
    fn new(quads: usize) -> QuadRow {
        QuadRow {
            significant: vec![0; quads],
            at_largest: vec![0; quads],
            largest: vec![0; quads],
            context: vec![0; quads],
            bound: vec![0; quads],
            largest_above: vec![0; quads + 1],
            codes: RowCodes {
                codeword_index: vec![0; quads],
                offset: vec![0; quads],
                known_exponents: vec![0; quads],
            },
        }
    }

    #[inline(always)]
    fn measure(&mut self, upper: &[u8], lower: &[u8]) {
        let quads = upper
            .as_chunks::<2>()
            .0
            .iter()
            .zip(lower.as_chunks::<2>().0);
        let outs = (self.significant.iter_mut().zip(&mut self.at_largest)).zip(&mut self.largest);
        for (((significant, at_largest), largest), (&[a, c], &[b, d])) in outs.zip(quads) {
            let mask = |a: bool, b: bool, c: bool, d: bool| {
                u8::from(a) | u8::from(b) << 1 | u8::from(c) << 2 | u8::from(d) << 3
            };
            let top = a.max(b).max(c).max(d);
            *significant = mask(a != 0, b != 0, c != 0, d != 0);
            *at_largest = mask(a == top, b == top, c == top, d == top);
            *largest = top;
        }
    }

    #[inline(always)]
    fn predict_first(&mut self) {
        let mut left = 0;
        for (context, &significant) in self.context.iter_mut().zip(&self.significant) {
            *context = left >> 1 | left & 1;
            left = significant;
        }
        let outs = self.bound.iter_mut().zip(&mut self.codes.offset);
        for ((bound, offset), &largest) in outs.zip(&self.largest) {
            *bound = largest.max(1);
            *offset = *bound - 1;
        }
    }

    #[inline(always)]
    fn predict_from_above(&mut self, above: &[u8]) {
        let pairs = above.as_chunks::<2>().0;
        for (largest, &[a, b]) in self.largest_above.iter_mut().zip(pairs) {
            *largest = a.max(b);
        }
        let (up_left, up_right) = (&self.largest_above, &self.largest_above[1..]);
        for ((context, &a), &b) in self.context.iter_mut().zip(up_left).zip(up_right) {
            *context = u8::from(a != 0) | u8::from(b != 0) << 2;
        }
        for (context, &left) in self.context[1..].iter_mut().zip(&self.significant) {
            *context |= u8::from(left & 0b1100 != 0) << 1;
        }
        let outs = self.bound.iter_mut().zip(&mut self.codes.offset);
        let quads = self.largest.iter().zip(&self.significant);
        for (((bound, offset), (&largest, &significant)), (&a, &b)) in
            outs.zip(quads).zip(up_left.iter().zip(up_right))
        {
            let has_several = significant & significant.wrapping_sub(1) != 0;
            let expected = a.max(b).saturating_sub(1).max(1);
            let predicted = if has_several { expected } else { 1 };
            *bound = largest.max(predicted);
            *offset = *bound - predicted;
        }
    }

    #[inline(always)]
    fn index_codewords(&mut self) {
        let quads = self.context.iter().zip(&self.significant);
        let quads = quads.zip(self.at_largest.iter().zip(&self.codes.offset));
        for (index, ((&context, &significant), (&at_largest, &offset))) in
            self.codes.codeword_index.iter_mut().zip(quads)
        {
            let at_largest = if offset == 0 { 0 } else { at_largest };
            *index = u16::from(context) << 8 | u16::from(significant << 4 | at_largest);
        }
    }
}

impl Writers {
    fn new(width: usize, height: usize) -> Writers {
        Writers {
            mel: MelWriter::new(),
            vlc: BackwardWriter::for_vlc(),
            magnitudes: ForwardWriter::new(width * height),
        }
    }

    fn finish(self) -> Vec<u8> {
        let mut data = self.magnitudes.finish();
        append_mel_and_vlc(&mut data, self.mel, self.vlc);
        data
    }

    #[inline(always)]
    fn quads(
        &mut self,
        codewords: &Codewords,
        row: &mut RowCodes,
        quads: std::ops::Range<usize>,
        offset_code: impl Fn(&mut MelWriter, [u8; 2]) -> OffsetPairCode,
    ) {
        let (indices, last_index) = row.codeword_index[quads.clone()].as_chunks::<2>();
        let (known, last_known) = row.known_exponents[quads.clone()].as_chunks_mut::<2>();
        let (row_offsets, last_offset) = row.offset[quads].as_chunks::<2>();
        for ((&[i, j], known), &pair) in indices.iter().zip(known).zip(row_offsets) {
            let [a, b] = [i, j].map(|i| codewords[usize::from(i)]);
            *known = [a.known_exponents(), b.known_exponents()];
            self.mel.add_significance(i);
            self.mel.add_significance(j);
            let offsets = offset_code(&mut self.mel, pair);
            let length = a.length() + b.length();
            let bits = a.bits() | b.bits() << a.length();
            self.vlc.put(
                u64::from(bits) | u64::from(offsets.bits) << length,
                length + u32::from(offsets.length),
            );
        }
        if let ([i], [known], [offset]) = (last_index, last_known, last_offset) {
            let codeword = codewords[usize::from(*i)];
            *known = codeword.known_exponents();
            self.mel.add_significance(*i);
            let offsets = offset_code(&mut self.mel, [*offset, 0]);
            self.vlc.put(codeword.bits().into(), codeword.length());
            self.vlc.put(offsets.bits.into(), offsets.length.into());
        }
    }

    #[inline(always)]
    fn magnitudes<W: Word>(&mut self, row: &QuadRow, [upper, lower]: [&[W]; 2]) {
        let samples = upper
            .as_chunks::<2>()
            .0
            .iter()
            .zip(lower.as_chunks::<2>().0);
        let quads = (row.significant.iter().zip(&row.codes.known_exponents)).zip(&row.bound);
        for (((&significant, &known), &bound), (&[a, c], &[b, d])) in quads.zip(samples) {
            if significant == 0 {
                continue;
            }
            for (i, value) in [a, b, c, d].into_iter().enumerate() {
                if significant >> i & 1 != 0 {
                    let length = u32::from(bound - (known >> i & 1));
                    self.magnitudes
                        .put(value.wide() & ((1 << length) - 1), length);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{
        FIRST_ROW_CODEWORDS, ForwardWriter, LATER_ROW_CODEWORDS, MelWriter, OFFSET_PAIR_CODES,
        RowCodes, Writers, first_row_offsets, later_row_offsets,
    };
    use std::arch::x86_64::*;

    const COLUMNS: usize = 16;
    const QUADS: usize = COLUMNS / 2;

    pub(super) fn is_available() -> bool {
        crate::decode::simd::cap() >= 1
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt")
    }

    #[derive(Clone, Copy, Default)]
    struct MelEvents {
        are_coded: u8,
        happened: u8,
    }

    static EVENTS_NEXT_TO_EACH_OTHER: [[u8; 16]; 16] = {
        let mut table = [[0; 16]; 16];
        let mut i = 0;
        while i < 16 * 16 {
            let (are_coded, happened) = (i / 16, i % 16);
            let (mut quad, mut count) = (0, 0);
            while quad < 4 {
                if are_coded >> quad & 1 != 0 {
                    table[are_coded][happened] |= ((happened >> quad & 1) << count) as u8;
                    count += 1;
                }
                quad += 1;
            }
            i += 1;
        }
        table
    };

    #[inline(always)]
    fn add_events(mel: &mut MelWriter, events: MelEvents) {
        for shift in [0, 4] {
            let are_coded = events.are_coded >> shift & 0xF;
            let happened = events.happened >> shift & 0xF;
            let happened = EVENTS_NEXT_TO_EACH_OTHER[usize::from(are_coded)][usize::from(happened)];
            mel.add_events(happened.into(), are_coded.count_ones());
        }
    }

    struct Rows {
        upper: Vec<[i16; COLUMNS]>,
        lower: Vec<[i16; COLUMNS]>,
        values: Vec<[[i16; COLUMNS]; 2]>,
        bounds: Vec<[[i16; COLUMNS]; 2]>,
        largest_above: Vec<u32>,
        codes: RowCodes,
        mel_events: Vec<MelEvents>,
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load(words: &[i16; COLUMNS]) -> __m256i {
        // SAFETY: `words` has 32 bytes.
        unsafe { _mm256_loadu_si256(words.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store(words: &mut [i16; COLUMNS], value: __m256i) {
        // SAFETY: `words` has 32 bytes.
        unsafe { _mm256_storeu_si256(words.as_mut_ptr().cast(), value) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_quads(quads: &[u32; QUADS]) -> __m256i {
        // SAFETY: `quads` has 32 bytes.
        unsafe { _mm256_loadu_si256(quads.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn bit_length(words: __m256i) -> __m256i {
        let low = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
        ));
        let high = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 5, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8,
        ));
        let nibble = _mm256_set1_epi8(0xF);
        let bytes = _mm256_max_epu8(
            _mm256_shuffle_epi8(low, _mm256_and_si256(words, nibble)),
            _mm256_shuffle_epi8(
                high,
                _mm256_and_si256(_mm256_srli_epi16::<4>(words), nibble),
            ),
        );
        let upper = _mm256_srli_epi16::<8>(bytes);
        let is_long = _mm256_cmpgt_epi16(upper, _mm256_setzero_si256());
        let upper = _mm256_add_epi16(upper, _mm256_and_si256(is_long, _mm256_set1_epi16(8)));
        _mm256_max_epi16(_mm256_and_si256(bytes, _mm256_set1_epi16(0xFF)), upper)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn quad_masks(is_set: __m256i) -> __m256i {
        let bits = _mm256_and_si256(is_set, _mm256_set1_epi32(0x0804_0201));
        let pairs = _mm256_maddubs_epi16(bits, _mm256_set1_epi8(1));
        _mm256_madd_epi16(pairs, _mm256_set1_epi16(1))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn left_neighbours(quads: __m256i, before: __m256i) -> __m256i {
        _mm256_alignr_epi8::<12>(quads, _mm256_permute2x128_si256::<0x21>(before, quads))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn four_times(quads: __m256i) -> __m256i {
        let first_bytes = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, -1, 0, -1, 0, -1, 0, -1, 8, -1, 8, -1, 8, -1, 8, -1,
        ));
        _mm256_shuffle_epi8(quads, first_bytes)
    }

    #[target_feature(enable = "avx2")]
    fn measure<const IS_FIRST_ROW: bool>(rows: &mut Rows) {
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi32(1);
        let (mut significant_before, mut last_exponents_before) = (zero, zero);
        for block in 0..rows.upper.len() {
            let first_quad = block * QUADS;
            let (upper, lower) = (load(&rows.upper[block]), load(&rows.lower[block]));
            let even = _mm256_unpacklo_epi16(upper, lower);
            let odd = _mm256_unpackhi_epi16(upper, lower);
            let samples = [
                _mm256_permute2x128_si256::<0x20>(even, odd),
                _mm256_permute2x128_si256::<0x31>(even, odd),
            ];
            let is_zero = samples.map(
                #[inline(always)]
                |s| _mm256_cmpeq_epi16(s, zero),
            );
            let mut exponents = [zero; 2];
            for half in 0..2 {
                let below = _mm256_sub_epi16(_mm256_abs_epi16(samples[half]), _mm256_set1_epi16(1));
                let doubled = _mm256_add_epi16(below, below);
                let sign = _mm256_srli_epi16::<15>(samples[half]);
                let value = _mm256_andnot_si256(is_zero[half], _mm256_or_si256(doubled, sign));
                store(&mut rows.values[block][half], value);
                let length = bit_length(_mm256_or_si256(value, _mm256_set1_epi16(1)));
                exponents[half] = _mm256_andnot_si256(is_zero[half], length);
            }
            let packed = _mm256_packus_epi16(exponents[0], exponents[1]);
            let exponents = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);

            let pairs = _mm256_max_epu8(exponents, _mm256_srli_epi32::<16>(exponents));
            let largest = _mm256_max_epu8(pairs, _mm256_srli_epi32::<8>(pairs));
            let largest_bytes = _mm256_shuffle_epi8(
                largest,
                _mm256_broadcastsi128_si256(_mm_setr_epi8(
                    0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12,
                )),
            );
            let largest = _mm256_and_si256(largest, _mm256_set1_epi32(0xFF));
            let at_largest = quad_masks(_mm256_cmpeq_epi8(exponents, largest_bytes));
            let significant = quad_masks(_mm256_cmpgt_epi8(exponents, zero));

            let left = left_neighbours(significant, significant_before);
            significant_before = significant;
            let (context, predicted) = if IS_FIRST_ROW {
                let context =
                    _mm256_or_si256(_mm256_srli_epi32::<1>(left), _mm256_and_si256(left, one));
                (context, one)
            } else {
                let above = &rows.largest_above[first_quad..][..QUADS + 1];
                let up_left = load_quads(above.first_chunk().expect("nine values"));
                let up_right = load_quads(above.last_chunk().expect("nine values"));
                let up_left_bit = _mm256_min_epu32(up_left, one);
                let up_right_bit = _mm256_slli_epi32::<2>(_mm256_min_epu32(up_right, one));
                let left_bit = _mm256_and_si256(
                    _mm256_cmpgt_epi32(left, _mm256_set1_epi32(3)),
                    _mm256_set1_epi32(2),
                );
                let context = _mm256_or_si256(_mm256_or_si256(up_left_bit, up_right_bit), left_bit);
                let expected = _mm256_sub_epi32(_mm256_max_epi32(up_left, up_right), one);
                let others = _mm256_and_si256(significant, _mm256_sub_epi32(significant, one));
                let has_several = _mm256_cmpgt_epi32(others, zero);
                let predicted = _mm256_max_epi32(_mm256_and_si256(expected, has_several), one);
                (context, predicted)
            };
            let bound = _mm256_max_epi32(largest, predicted);
            let offset = _mm256_sub_epi32(bound, predicted);

            let last_exponents = _mm256_srli_epi32::<24>(exponents);
            let first_exponents =
                _mm256_and_si256(_mm256_srli_epi32::<8>(exponents), _mm256_set1_epi32(0xFF));
            let from_left = left_neighbours(last_exponents, last_exponents_before);
            last_exponents_before = last_exponents;
            let above: &mut [u32; QUADS] = rows.largest_above[first_quad..]
                .first_chunk_mut()
                .expect("eight values");
            let largest_above = _mm256_max_epi32(first_exponents, from_left);
            // SAFETY: `above` has 32 bytes.
            unsafe { _mm256_storeu_si256(above.as_mut_ptr().cast(), largest_above) };

            let bounds = [
                _mm256_cvtepu32_epi64(_mm256_castsi256_si128(bound)),
                _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(bound)),
            ];
            for half in 0..2 {
                let bounds = _mm256_andnot_si256(is_zero[half], four_times(bounds[half]));
                store(&mut rows.bounds[block][half], bounds);
            }

            let at_largest = _mm256_and_si256(at_largest, _mm256_cmpgt_epi32(offset, zero));
            let index = _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_slli_epi32::<8>(context),
                    _mm256_slli_epi32::<4>(significant),
                ),
                at_largest,
            );
            let are_coded = _mm256_castsi256_ps(_mm256_cmpeq_epi32(context, zero));
            let happened = _mm256_castsi256_ps(_mm256_cmpgt_epi32(significant, zero));
            rows.mel_events[block] = MelEvents {
                are_coded: _mm256_movemask_ps(are_coded) as u8,
                happened: _mm256_movemask_ps(happened) as u8,
            };
            let packed = _mm256_packus_epi32(index, offset);
            let packed = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);
            let (indices, offsets) = (
                _mm256_castsi256_si128(packed),
                _mm256_extracti128_si256::<1>(packed),
            );
            let index: &mut [u16; QUADS] = rows.codes.codeword_index[first_quad..]
                .first_chunk_mut()
                .expect("eight values");
            // SAFETY: `index` has 16 bytes.
            unsafe { _mm_storeu_si128(index.as_mut_ptr().cast(), indices) };
            let offset: &mut [u8; QUADS] = rows.codes.offset[first_quad..]
                .first_chunk_mut()
                .expect("eight values");
            // SAFETY: `offset` has eight bytes.
            unsafe {
                _mm_storel_epi64(
                    offset.as_mut_ptr().cast(),
                    _mm_packus_epi16(offsets, offsets),
                );
            }
        }
        let end = rows.upper.len() * QUADS;
        rows.largest_above[end] = _mm256_extract_epi32::<7>(last_exponents_before) as u32;
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn later_row_blocks(writers: &mut Writers, rows: &mut Rows, blocks: usize) {
        let codes = &mut rows.codes;
        let indices = &codes.codeword_index.as_chunks::<QUADS>().0[..blocks];
        let offsets = codes.offset.as_chunks::<QUADS>().0;
        let known = codes.known_exponents.as_chunks_mut::<QUADS>().0;
        for (((indices, offsets), known), &mel_events) in
            (indices.iter().zip(offsets).zip(known)).zip(&rows.mel_events)
        {
            if mel_events.are_coded != 0 {
                add_events(&mut writers.mel, mel_events);
            }
            for half in 0..2 {
                let (mut bits, mut length) = (0, 0);
                for pair in 0..2 {
                    let first = 4 * half + 2 * pair;
                    let [a, b] = [first, first + 1]
                        .map(|quad| LATER_ROW_CODEWORDS[usize::from(indices[quad] & 2047)]);
                    known[first] = a.known_exponents();
                    known[first + 1] = b.known_exponents();
                    let [a_offset, b_offset] =
                        [first, first + 1].map(|quad| usize::from(offsets[quad] & 31));
                    let code = &OFFSET_PAIR_CODES[a_offset][b_offset];
                    bits |= u64::from(a.bits()) << length;
                    length += a.length();
                    bits |= u64::from(b.bits()) << length;
                    length += b.length();
                    bits |= u64::from(code.bits) << length;
                    length += u32::from(code.length);
                }
                debug_assert!(length <= 64);
                writers.vlc.put(bits, length);
            }
        }
    }

    struct JoinedPairs {
        bits: [u64; 4],
        lengths: [u64; 4],
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn join(values: __m256i, lengths: __m256i) -> JoinedPairs {
        let low = _mm256_set1_epi32(0xFFFF);
        let ones = _mm256_set1_epi32(-1);
        let first_length = _mm256_and_si256(lengths, low);
        let second_length = _mm256_srli_epi32::<16>(lengths);
        let first = _mm256_andnot_si256(
            _mm256_sllv_epi32(ones, first_length),
            _mm256_and_si256(values, low),
        );
        let second = _mm256_andnot_si256(
            _mm256_sllv_epi32(ones, second_length),
            _mm256_srli_epi32::<16>(values),
        );
        let halves = _mm256_or_si256(first, _mm256_sllv_epi32(second, first_length));
        let half_lengths = _mm256_add_epi32(first_length, second_length);

        let low = _mm256_set1_epi64x(0xFFFF_FFFF);
        let first_length = _mm256_and_si256(half_lengths, low);
        let second = _mm256_sllv_epi64(_mm256_srli_epi64::<32>(halves), first_length);
        let quads = _mm256_or_si256(_mm256_and_si256(halves, low), second);
        let quad_lengths = _mm256_add_epi64(first_length, _mm256_srli_epi64::<32>(half_lengths));

        let following = _mm256_unpackhi_epi64(quads, quads);
        let shift = _mm256_unpacklo_epi64(quad_lengths, quad_lengths);
        let rest = _mm256_srlv_epi64(following, _mm256_sub_epi64(_mm256_set1_epi64x(64), shift));
        let joined = _mm256_or_si256(quads, _mm256_sllv_epi64(following, shift));
        let mut out = JoinedPairs {
            bits: [0; 4],
            lengths: [0; 4],
        };
        // SAFETY: both arrays have 32 bytes.
        unsafe {
            let bits = _mm256_unpacklo_epi64(joined, rest);
            _mm256_storeu_si256(out.bits.as_mut_ptr().cast(), bits);
            _mm256_storeu_si256(out.lengths.as_mut_ptr().cast(), quad_lengths);
        }
        out
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn magnitudes(out: &mut ForwardWriter, rows: &Rows) {
        let bits = _mm256_set1_epi64x(0x0008_0004_0002_0001);
        let known = rows.codes.known_exponents.as_chunks::<4>().0;
        let blocks = rows.values.as_flattened().iter();
        for ((values, bounds), known) in blocks.zip(rows.bounds.as_flattened()).zip(known) {
            let known = _mm_cvtsi32_si128(i32::from_le_bytes(*known));
            let known = four_times(_mm256_cvtepu8_epi64(known));
            let is_known = _mm256_cmpeq_epi16(_mm256_and_si256(known, bits), bits);
            let pairs = join(load(values), _mm256_add_epi16(load(bounds), is_known));
            for pair in 0..2 {
                let length = (pairs.lengths[2 * pair] + pairs.lengths[2 * pair + 1]) as u32;
                if length <= 64 {
                    out.put(pairs.bits[2 * pair], length);
                } else {
                    out.put(pairs.bits[2 * pair], 64);
                    out.put(pairs.bits[2 * pair + 1], length - 64);
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn load_row(out: &mut [[i16; COLUMNS]], row: impl Iterator<Item = (u16, bool)>, plane: u32) {
        for (sample, (magnitude, is_negative)) in out.as_flattened_mut().iter_mut().zip(row) {
            let magnitude = (magnitude >> plane) as i16;
            *sample = if is_negative {
                magnitude.wrapping_neg()
            } else {
                magnitude
            };
        }
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(super) fn cleanup<I: Iterator<Item = (u16, bool)>>(
        width: usize,
        height: usize,
        row: impl Fn(usize) -> I,
        plane: u32,
    ) -> Vec<u8> {
        let mut writers = Writers::new(width, height);
        let blocks = width.div_ceil(COLUMNS);
        let quads = width.div_ceil(2);
        let mut rows = Rows {
            upper: vec![[0; COLUMNS]; blocks],
            lower: vec![[0; COLUMNS]; blocks],
            values: vec![[[0; COLUMNS]; 2]; blocks],
            bounds: vec![[[0; COLUMNS]; 2]; blocks],
            largest_above: vec![0; blocks * QUADS + 1],
            mel_events: vec![MelEvents::default(); blocks],
            codes: RowCodes {
                codeword_index: vec![0; blocks * QUADS],
                offset: vec![0; blocks * QUADS],
                known_exponents: vec![0; blocks * QUADS],
            },
        };
        for y in (0..height).step_by(2) {
            load_row(&mut rows.upper, row(y), plane);
            if y + 1 < height {
                load_row(&mut rows.lower, row(y + 1), plane);
            } else {
                rows.lower.fill([0; COLUMNS]);
            }
            if y == 0 {
                measure::<true>(&mut rows);
                writers.quads(
                    &FIRST_ROW_CODEWORDS,
                    &mut rows.codes,
                    0..quads,
                    first_row_offsets,
                );
            } else {
                measure::<false>(&mut rows);
                let whole_blocks = width / COLUMNS;
                later_row_blocks(&mut writers, &mut rows, whole_blocks);
                writers.quads(
                    &LATER_ROW_CODEWORDS,
                    &mut rows.codes,
                    whole_blocks * QUADS..quads,
                    later_row_offsets,
                );
            }
            magnitudes(&mut writers.magnitudes, &rows);
        }
        writers.finish()
    }
}

#[inline(always)]
fn cleanup<W: Word, I: Iterator<Item = (W, bool)>>(
    width: usize,
    height: usize,
    row: impl Fn(usize) -> I,
    plane: u32,
) -> Vec<u8> {
    let mut writers = Writers::new(width, height);
    let mut upper = Row::new(width);
    let mut lower = Row::new(width);
    let mut above = vec![0; lower.exponents.len()];
    let quad_count = width.div_ceil(2);
    let mut quads = QuadRow::new(quad_count);
    for y in (0..height).step_by(2) {
        upper.load(&row, y, plane);
        if y + 1 < height {
            lower.load(&row, y + 1, plane);
        } else {
            lower.clear();
        }
        let exponents = [&upper, &lower].map(|r| &r.exponents[Row::<W>::LEFT_PADDING..]);
        quads.measure(exponents[0], exponents[1]);
        if y == 0 {
            quads.predict_first();
            quads.index_codewords();
            writers.quads(
                &FIRST_ROW_CODEWORDS,
                &mut quads.codes,
                0..quad_count,
                first_row_offsets,
            );
        } else {
            quads.predict_from_above(&above);
            quads.index_codewords();
            writers.quads(
                &LATER_ROW_CODEWORDS,
                &mut quads.codes,
                0..quad_count,
                later_row_offsets,
            );
        }
        writers.magnitudes(&quads, [&upper.values, &lower.values]);
        std::mem::swap(&mut above, &mut lower.exponents);
    }
    writers.finish()
}

fn refinement<W: Word, I: Iterator<Item = (W, bool)>>(
    width: usize,
    height: usize,
    row: impl Fn(usize) -> I,
    plane: u32,
    is_causal: bool,
) -> Vec<u8> {
    let samples: Vec<(u64, bool)> = (0..height)
        .flat_map(row)
        .map(|(magnitude, is_negative)| (magnitude.wide() >> plane, is_negative))
        .collect();
    let was_significant = |x: usize, y: usize| samples[y * width + x].0 > 1;
    let stride = width + 2;
    let mut significant = vec![false; stride * (height + 2)];
    for y in 0..height {
        for x in 0..width {
            significant[(y + 1) * stride + x + 1] = was_significant(x, y);
        }
    }
    let mut propagation = ForwardWriter::new(width * height / 4);
    let mut magnitudes = BackwardWriter::for_magnitude_refinement();
    for top in (0..height).step_by(4) {
        let rows = top..(top + 4).min(height);
        for left in (0..width).step_by(4) {
            let mut signs = 0;
            let mut sign_count = 0;
            for x in left..(left + 4).min(width) {
                for y in rows.clone() {
                    let (bits, is_negative) = samples[y * width + x];
                    if was_significant(x, y) {
                        magnitudes.put(bits & 1, 1);
                        continue;
                    }
                    let at = (y + 1) * stride + x + 1;
                    let is_below_hidden = is_causal && y % 4 == 3;
                    let above = &significant[at - stride - 1..][..3];
                    let beside = [significant[at - 1], significant[at + 1]];
                    let below = &significant[at + stride - 1..][..3];
                    if above.contains(&true)
                        || beside.contains(&true)
                        || !is_below_hidden && below.contains(&true)
                    {
                        propagation.put(bits, 1);
                        if bits == 1 {
                            significant[at] = true;
                            signs |= u64::from(is_negative) << sign_count;
                            sign_count += 1;
                        }
                    }
                }
            }
            propagation.put(signs, sign_count);
        }
    }
    join_refinement(propagation, magnitudes)
}

fn join_refinement(mut propagation: ForwardWriter, mut magnitudes: BackwardWriter) -> Vec<u8> {
    propagation.write_full_bytes();
    magnitudes.write_full_bytes();
    let propagation_byte = propagation.pending.bits as u8;
    // decoders skip the top bit of a byte after 0xFF, so that byte is written even when empty
    let stuffed_bit = if propagation.is_after_ff { 0x80 } else { 0 };
    let propagation_mask = propagation.pending.mask() | stuffed_bit;
    let [magnitude_byte, magnitude_mask] = magnitudes.last_byte_and_mask();
    let mut out = propagation.bytes;
    if propagation_mask | magnitude_mask != 0 {
        let shared = propagation_byte | magnitude_byte;
        let is_shared = (shared ^ propagation_byte) & propagation_mask == 0
            && (shared ^ magnitude_byte) & magnitude_mask == 0;
        out.push(if is_shared { shared } else { propagation_byte });
        if !is_shared {
            magnitudes.backward_bytes.push(magnitude_byte);
        }
    }
    out.extend(magnitudes.backward_bytes.iter().rev());
    out
}

#[derive(Clone, Copy)]
struct BlockParameters<'a> {
    width: usize,
    height: usize,
    largest_magnitude: u64,
    cleanup_planes: &'a [u8],
    is_causal: bool,
}

fn encode_sets<W: Word, I: Iterator<Item = (W, bool)>>(
    parameters: BlockParameters,
    row: impl Fn(usize) -> I,
) -> CodedBlock<'static> {
    let BlockParameters {
        width,
        height,
        largest_magnitude,
        cleanup_planes,
        is_causal,
    } = parameters;
    let used_planes = 64 - largest_magnitude.leading_zeros();
    if used_planes == 0 {
        return CodedBlock::default();
    }
    let mut planes: Vec<u32> = (cleanup_planes.iter())
        .map(|&plane| u32::from(plane))
        .filter(|&plane| plane < used_planes)
        .collect();
    if planes.is_empty() {
        planes.push(used_planes - 1);
    }
    let first = planes[0];
    let mut data = Vec::new();
    let mut passes: Vec<PassPoint> = Vec::new();
    let pass_end = |data: &Vec<u8>| PassPoint {
        rate: data.len() as u32,
        dist: 0.0,
    };
    for plane in planes {
        passes.resize(3 * (first - plane) as usize, pass_end(&data));
        let coded = tuned(
            #[inline(always)]
            || W::cleanup(width, height, &row, plane),
        );
        data.extend(coded);
        passes.push(pass_end(&data));
        if plane > 0 {
            data.extend(refinement(width, height, &row, plane - 1, is_causal));
            passes.extend([pass_end(&data); 2]);
        }
    }
    CodedBlock {
        planes: first + 1,
        data: data.into(),
        passes,
    }
}

pub(crate) fn encode_block(
    width: usize,
    height: usize,
    src: Src,
    cleanup_planes: &[u8],
    is_causal: bool,
) -> CodedBlock<'static> {
    const LARGEST_IN_16_BITS: u32 = i16::MAX as u32;
    #[inline(always)]
    fn row<T>(values: &[T], stride: usize, y: usize, width: usize) -> std::slice::Iter<'_, T> {
        values[y * stride..][..width].iter()
    }
    #[inline(always)]
    fn largest<T: Copy, M: Ord + Copy + Default>(
        values: &[T],
        stride: usize,
        [width, height]: [usize; 2],
        magnitude: impl Fn(T) -> M,
    ) -> M {
        crate::decode::simd::wide(
            #[inline(always)]
            || {
                (0..height).fold(M::default(), |largest, y| {
                    row(values, stride, y, width)
                        .fold(largest, |largest, &v| largest.max(magnitude(v)))
                })
            },
        )
    }
    let size = [width, height];
    let parameters = |largest_magnitude| BlockParameters {
        width,
        height,
        largest_magnitude,
        cleanup_planes,
        is_causal,
    };
    match src {
        Src::Int { values, stride } | Src::Exact { values, stride, .. } => {
            let largest = largest(values, stride, size, i32::unsigned_abs);
            let parameters = parameters(largest.into());
            if largest > LARGEST_IN_16_BITS {
                return encode_sets(
                    parameters,
                    #[inline(always)]
                    |y| row(values, stride, y, width).map(|&v| (v.unsigned_abs(), v < 0)),
                );
            }
            encode_sets(
                parameters,
                #[inline(always)]
                |y| row(values, stride, y, width).map(|&v| (v.unsigned_abs() as u16, v < 0)),
            )
        }
        Src::Short { values, stride } => encode_sets(
            parameters(largest(values, stride, size, i16::unsigned_abs).into()),
            #[inline(always)]
            |y| row(values, stride, y, width).map(|&v| (v.unsigned_abs(), v < 0)),
        ),
        Src::Quant { values, stride } => encode_sets(
            parameters((largest(values, stride, size, i16::unsigned_abs) >> 4).into()),
            #[inline(always)]
            |y| row(values, stride, y, width).map(|&v| (v.unsigned_abs() >> 4, v < 0)),
        ),
        Src::Float {
            values,
            stride,
            inv,
        } => {
            // floats without their sign bit are in the same order as their bits
            let largest_bits = largest(values, stride, size, |v| v.abs().to_bits());
            let largest = (f64::from(f32::from_bits(largest_bits)) * inv) as u32;
            let parameters = parameters(largest.into());
            if largest > LARGEST_IN_16_BITS {
                return encode_sets(
                    parameters,
                    #[inline(always)]
                    |y| {
                        row(values, stride, y, width)
                            .map(move |&v| ((f64::from(v).abs() * inv) as u32, v < 0.0))
                    },
                );
            }
            encode_sets(
                parameters,
                #[inline(always)]
                |y| {
                    row(values, stride, y, width).map(move |&v| {
                        let magnitude = f64::from(v).abs() * inv;
                        // SAFETY: `largest` is the largest magnitude and fits.
                        let magnitude = unsafe { magnitude.to_int_unchecked::<i32>() };
                        (magnitude as u16, v < 0.0)
                    })
                },
            )
        }
        Src::Long { values, stride } => encode_sets(
            parameters(largest(values, stride, size, i64::unsigned_abs)),
            #[inline(always)]
            |y| row(values, stride, y, width).map(|&v| (v.unsigned_abs(), v < 0)),
        ),
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn avx2_and_plain_blocks_have_the_same_bytes() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 7u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for (width, height) in [
            (64, 64),
            (1, 5),
            (7, 3),
            (33, 18),
            (1024, 4),
            (4, 1024),
            (13, 64),
        ] {
            for bits in 1..=15 {
                for kind in 0..3 {
                    let samples: Vec<(u16, bool)> = (0..width * height)
                        .map(|_| {
                            let full = (1 << bits) - 1;
                            let magnitude = match kind {
                                0 => random() & full,
                                1 => (random() & full) >> (random() % 32),
                                _ => full,
                            };
                            (magnitude as u16, random() & 1 == 1)
                        })
                        .collect();
                    let row = |y: usize| samples[y * width..][..width].iter().copied();
                    let [plain, avx2] = [
                        cleanup(width, height, row, 0),
                        u16::cleanup(width, height, row, 0),
                    ];
                    let wide_row = |y| row(y).map(|(magnitude, sign)| (u32::from(magnitude), sign));
                    let wide = cleanup(width, height, wide_row, 0);
                    assert!(plain == avx2, "{width}x{height} {bits} bits, kind {kind}");
                    assert!(plain == wide, "{width}x{height} {bits} bits, kind {kind}");
                }
            }
        }
    }
}
