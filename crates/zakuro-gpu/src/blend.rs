//! the PICA200's output merger, how a fragment combines w/ what's already in the color buffer

use crate::registers::*;

/// register holding the constant color the Constant* factors read
const REG_BLEND_COLOR: usize = 0x0103;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Equation {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

impl Equation {
    fn from_raw(value: u32) -> Equation {
        match value & 0x7 {
            1 => Equation::Subtract,
            2 => Equation::ReverseSubtract,
            3 => Equation::Min,
            4 => Equation::Max,
            // 0, plus the undocumented 5 to 7, hardware treats those as add
            _ => Equation::Add,
        }
    }

    fn apply(self, source: f32, source_factor: f32, dest: f32, dest_factor: f32) -> f32 {
        let s = source * source_factor;
        let d = dest * dest_factor;
        match self {
            Equation::Add => s + d,
            Equation::Subtract => s - d,
            Equation::ReverseSubtract => d - s,
            // the factors count here too, unlike in OpenGL
            Equation::Min => s.min(d),
            Equation::Max => s.max(d),
        }
        .clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Factor {
    Zero,
    One,
    SourceColor,
    OneMinusSourceColor,
    DestColor,
    OneMinusDestColor,
    SourceAlpha,
    OneMinusSourceAlpha,
    DestAlpha,
    OneMinusDestAlpha,
    ConstantColor,
    OneMinusConstantColor,
    ConstantAlpha,
    OneMinusConstantAlpha,
    SourceAlphaSaturate,
}

impl Factor {
    fn from_raw(value: u32) -> Factor {
        match value & 0xF {
            0 => Factor::Zero,
            1 => Factor::One,
            2 => Factor::SourceColor,
            3 => Factor::OneMinusSourceColor,
            4 => Factor::DestColor,
            5 => Factor::OneMinusDestColor,
            6 => Factor::SourceAlpha,
            7 => Factor::OneMinusSourceAlpha,
            8 => Factor::DestAlpha,
            9 => Factor::OneMinusDestAlpha,
            10 => Factor::ConstantColor,
            11 => Factor::OneMinusConstantColor,
            12 => Factor::ConstantAlpha,
            13 => Factor::OneMinusConstantAlpha,
            14 => Factor::SourceAlphaSaturate,
            // 15 is undocumented, Citra treats it as one
            _ => Factor::One,
        }
    }

    /// the factor's value for one channel
    fn value(
        self,
        channel: usize,
        source: [f32; 4],
        dest: [f32; 4],
        constant: [f32; 4],
    ) -> f32 {
        match self {
            Factor::Zero => 0.0,
            Factor::One => 1.0,
            Factor::SourceColor => source[channel],
            Factor::OneMinusSourceColor => 1.0 - source[channel],
            Factor::DestColor => dest[channel],
            Factor::OneMinusDestColor => 1.0 - dest[channel],
            Factor::SourceAlpha => source[3],
            Factor::OneMinusSourceAlpha => 1.0 - source[3],
            Factor::DestAlpha => dest[3],
            Factor::OneMinusDestAlpha => 1.0 - dest[3],
            Factor::ConstantColor => constant[channel],
            Factor::OneMinusConstantColor => 1.0 - constant[channel],
            Factor::ConstantAlpha => constant[3],
            Factor::OneMinusConstantAlpha => 1.0 - constant[3],
            Factor::SourceAlphaSaturate => {
                if channel == 3 {
                    1.0
                } else {
                    source[3].min(1.0 - dest[3])
                }
            }
        }
    }
}

/// a decoded blend configuration
#[derive(Debug, Clone, Copy)]
pub struct Blend {
    color_equation: Equation,
    alpha_equation: Equation,
    color_source: Factor,
    color_dest: Factor,
    alpha_source: Factor,
    alpha_dest: Factor,
    constant: [f32; 4],
}

impl Blend {
    /// reads the blend config, or None when the output merger's in logic op mode instead of blending
    pub fn read(registers: &[u32]) -> Option<Blend> {
        // bit 8 of the color operation register picks blending over the logic op
        if registers[REG_COLOR_OPERATION] & 0x100 == 0 {
            return None;
        }
        let config = registers[REG_BLEND_FUNC];
        let constant = registers[REG_BLEND_COLOR];
        Some(Blend {
            color_equation: Equation::from_raw(config),
            alpha_equation: Equation::from_raw(config >> 8),
            color_source: Factor::from_raw(config >> 16),
            color_dest: Factor::from_raw(config >> 20),
            alpha_source: Factor::from_raw(config >> 24),
            alpha_dest: Factor::from_raw(config >> 28),
            constant: [
                (constant & 0xFF) as f32 / 255.0,
                ((constant >> 8) & 0xFF) as f32 / 255.0,
                ((constant >> 16) & 0xFF) as f32 / 255.0,
                ((constant >> 24) & 0xFF) as f32 / 255.0,
            ],
        })
    }

    /// combines a fragment w/ the pixel already in the buffer
    pub fn apply(&self, source: [f32; 4], dest: [f32; 4]) -> [f32; 4] {
        let mut out = [0.0; 4];
        for (channel, value) in out.iter_mut().enumerate().take(3) {
            *value = self.color_equation.apply(
                source[channel],
                self.color_source.value(channel, source, dest, self.constant),
                dest[channel],
                self.color_dest.value(channel, source, dest, self.constant),
            );
        }
        out[3] = self.alpha_equation.apply(
            source[3],
            self.alpha_source.value(3, source, dest, self.constant),
            dest[3],
            self.alpha_dest.value(3, source, dest, self.constant),
        );
        out
    }
}

/// what the output merger does w/ a fragment and the pixel under it when it's not blending, bit by bit, in the PICA's order
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogicOp {
    Clear,
    And,
    AndReverse,
    Copy,
    Set,
    CopyInverted,
    Noop,
    Invert,
    Nand,
    Or,
    Nor,
    Xor,
    Equivalent,
    AndInverted,
    OrReverse,
    OrInverted,
}

impl LogicOp {
    const ALL: [LogicOp; 16] = [
        LogicOp::Clear,
        LogicOp::And,
        LogicOp::AndReverse,
        LogicOp::Copy,
        LogicOp::Set,
        LogicOp::CopyInverted,
        LogicOp::Noop,
        LogicOp::Invert,
        LogicOp::Nand,
        LogicOp::Or,
        LogicOp::Nor,
        LogicOp::Xor,
        LogicOp::Equivalent,
        LogicOp::AndInverted,
        LogicOp::OrReverse,
        LogicOp::OrInverted,
    ];

    /// the logic op in use, none when the output merger blends or just copies, which leaves the fragment as is
    pub fn read(registers: &[u32]) -> Option<LogicOp> {
        if registers[REG_COLOR_OPERATION] & 0x100 != 0 {
            return None;
        }
        Some(LogicOp::ALL[(registers[REG_LOGIC_OP] & 0xF) as usize]).filter(|&op| op != LogicOp::Copy)
    }

    /// combines a channel of the fragment w/ the one in the buffer
    pub fn apply(self, source: u8, dest: u8) -> u8 {
        match self {
            LogicOp::Clear => 0,
            LogicOp::And => source & dest,
            LogicOp::AndReverse => source & !dest,
            LogicOp::Copy => source,
            LogicOp::Set => 0xFF,
            LogicOp::CopyInverted => !source,
            LogicOp::Noop => dest,
            LogicOp::Invert => !dest,
            LogicOp::Nand => !(source & dest),
            LogicOp::Or => source | dest,
            LogicOp::Nor => !(source | dest),
            LogicOp::Xor => source ^ dest,
            LogicOp::Equivalent => !(source ^ dest),
            LogicOp::AndInverted => !source & dest,
            LogicOp::OrReverse => source | !dest,
            LogicOp::OrInverted => !source | dest,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registers(blend_func: u32) -> Vec<u32> {
        let mut registers = vec![0u32; 0x300];
        registers[REG_COLOR_OPERATION] = 0x100;
        registers[REG_BLEND_FUNC] = blend_func;
        registers
    }

    /// ordinary transparency, add, source alpha, one minus source alpha, what almost every UI draw sets up
    #[test]
    fn standard_transparency_mixes_by_source_alpha() {
        // equation add (0) for both, src = SrcAlpha (6), dst = 1 minus SrcAlpha (7)
        let blend = Blend::read(&registers(0x7676_0000)).unwrap();
        let out = blend.apply([1.0, 0.0, 0.0, 0.25], [0.0, 0.0, 1.0, 1.0]);
        assert!((out[0] - 0.25).abs() < 1e-5, "red {}", out[0]);
        assert!((out[2] - 0.75).abs() < 1e-5, "blue {}", out[2]);
    }

    /// additive, source and destination both at factor one
    #[test]
    fn additive_blending_brightens() {
        let blend = Blend::read(&registers(0x1111_0000)).unwrap();
        let out = blend.apply([0.25, 0.25, 0.25, 1.0], [0.5, 0.5, 0.5, 1.0]);
        assert!((out[0] - 0.75).abs() < 1e-5, "red {}", out[0]);
    }

    /// max weighs both sides first, Super Mystery Dungeon fades what's drawn over a cleared buffer w/ it
    #[test]
    fn min_and_max_weigh_both_sides() {
        // max for both, src = ConstantColor (10), dst = One (1)
        let mut max = registers(0x1A1A_0404);
        max[REG_BLEND_COLOR] = 0x7F00_00FF;
        let out = Blend::read(&max).unwrap().apply([0.5, 1.0, 1.0, 1.0], [0.25, 0.25, 0.0, 0.0]);
        assert_eq!(out, [0.5, 0.25, 0.0, 127.0 / 255.0]);
        // min for both, src = One, dst = SrcAlpha (6)
        let min = registers(0x6161_0303);
        assert_eq!(Blend::read(&min).unwrap().apply([0.5, 0.25, 1.0, 0.5], [0.75, 1.0, 0.5, 1.0]), [0.375, 0.25, 0.25, 0.5]);
    }

    /// shadow volumes mark the stencil buffer w/ a logic op that leaves the colors alone
    #[test]
    fn noop_keeps_the_buffer() {
        let mut registers = registers(0);
        registers[REG_COLOR_OPERATION] = 0;
        registers[REG_LOGIC_OP] = 6;
        let op = LogicOp::read(&registers).unwrap();
        assert_eq!(op, LogicOp::Noop);
        assert_eq!(op.apply(0x00, 0x7F), 0x7F);
        registers[REG_LOGIC_OP] = 3;
        assert!(LogicOp::read(&registers).is_none());
        registers[REG_LOGIC_OP] = 11;
        assert_eq!(LogicOp::read(&registers).unwrap().apply(0xF0, 0x3C), 0xCC);
    }

    #[test]
    fn logic_op_mode_is_not_blending() {
        let mut registers = registers(0);
        registers[REG_COLOR_OPERATION] = 0;
        assert!(Blend::read(&registers).is_none());
    }
}
