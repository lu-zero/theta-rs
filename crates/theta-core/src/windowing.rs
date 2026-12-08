//! Token-axis windowing: split tokenized weights into fixed-size windows and
//! stitch them back together.

use crate::tokenizer::TokenizedWeights;

/// A fixed-size chunk of token rows.
///
/// Every window holds exactly `window_size` token rows of `width` values:
/// `tokens` and `mask` are flattened row-major, and `positions` has one
/// `(layer, row, col)` entry per token row.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenWindow {
    pub tokens: Vec<f32>,
    pub mask: Vec<bool>,
    pub positions: Vec<[i32; 3]>,
}

/// Split tokenized weights into windows of `window_size` token rows.
///
/// The final window is right-padded when the row count is not an exact
/// multiple: zero tokens, `false` mask entries, and synthetic positions that
/// keep the layer constant, continue the row from the last real position, and
/// reset the column to zero.
///
/// # Panics
///
/// Panics if `window_size` is zero.
pub fn make_windows(tokenized: &TokenizedWeights, window_size: usize) -> Vec<TokenWindow> {
    assert!(window_size > 0, "window_size must be positive");
    let width = tokenized.width;
    let rows = tokenized.rows();
    let mut windows = Vec::with_capacity(rows.div_ceil(window_size));
    for start in (0..rows).step_by(window_size) {
        let end = (start + window_size).min(rows);
        let mut tokens = tokenized.tokens[start * width..end * width].to_vec();
        let mut mask = tokenized.mask[start * width..end * width].to_vec();
        let mut positions = tokenized.positions[start..end].to_vec();
        let pad = window_size - (end - start);
        if pad > 0 {
            tokens.resize(window_size * width, 0.0);
            mask.resize(window_size * width, false);
            let last = positions[positions.len() - 1];
            positions.extend((1..=pad).map(|offset| [last[0], last[1] + offset as i32, 0]));
        }
        windows.push(TokenWindow {
            tokens,
            mask,
            positions,
        });
    }
    windows
}

/// Concatenate windows and drop token rows whose mask has no `true` entries.
///
/// Padding rows produced by [`make_windows`] are all-`false` and therefore
/// removed, restoring the original token stream.
///
/// # Panics
///
/// Panics if `windows` is empty or `width` is zero.
pub fn stitch_windows(windows: &[TokenWindow], width: usize) -> TokenizedWeights {
    assert!(
        !windows.is_empty(),
        "cannot stitch an empty list of windows"
    );
    assert!(width > 0, "width must be positive");
    let mut tokens = Vec::new();
    let mut mask = Vec::new();
    let mut positions = Vec::new();
    for window in windows {
        tokens.extend_from_slice(&window.tokens);
        mask.extend_from_slice(&window.mask);
        positions.extend_from_slice(&window.positions);
    }

    let mut stitched = TokenizedWeights {
        tokens: Vec::new(),
        mask: Vec::new(),
        positions: Vec::new(),
        width,
    };
    for (row, position) in positions.iter().enumerate() {
        let start = row * width;
        let end = start + width;
        if mask[start..end].iter().any(|v| *v) {
            stitched.tokens.extend_from_slice(&tokens[start..end]);
            stitched.mask.extend_from_slice(&mask[start..end]);
            stitched.positions.push(*position);
        }
    }
    stitched
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weights(rows: usize, width: usize) -> TokenizedWeights {
        TokenizedWeights {
            tokens: (0..rows * width).map(|i| i as f32 + 1.0).collect(),
            mask: (0..rows * width).map(|i| i % width == 0).collect(),
            positions: (0..rows)
                .map(|i| [i as i32 / 2, 10 + i as i32, i as i32 % 3])
                .collect(),
            width,
        }
    }

    #[test]
    fn exact_multiple_has_no_padding() {
        let input = weights(4, 3);
        let windows = make_windows(&input, 2);
        assert_eq!(windows.len(), 2);
        for (w, window) in windows.iter().enumerate() {
            assert_eq!(window.positions.len(), 2);
            assert_eq!(window.tokens.len(), 2 * 3);
            assert_eq!(window.mask.len(), 2 * 3);
            assert_eq!(window.tokens, input.tokens[w * 6..(w + 1) * 6]);
            assert_eq!(window.mask, input.mask[w * 6..(w + 1) * 6]);
            assert_eq!(window.positions, input.positions[w * 2..(w + 1) * 2]);
        }
    }

    #[test]
    fn partial_final_window_is_padded() {
        let input = weights(5, 3);
        let windows = make_windows(&input, 2);
        assert_eq!(windows.len(), 3);
        let last = &windows[2];
        assert_eq!(last.positions.len(), 2);
        assert_eq!(last.tokens.len(), 2 * 3);
        assert_eq!(last.mask.len(), 2 * 3);
        // One real row followed by a zero token with an all-false mask.
        assert_eq!(last.tokens[..3], input.tokens[12..15]);
        assert_eq!(last.tokens[3..], [0.0; 3]);
        assert_eq!(last.mask[..3], input.mask[12..15]);
        assert_eq!(last.mask[3..], [false; 3]);
        // The synthetic position keeps the layer, continues the row, and
        // zeroes the column.
        let real = input.positions[4];
        assert_eq!(last.positions, [real, [real[0], real[1] + 1, 0]]);
    }

    #[test]
    fn make_then_stitch_round_trips() {
        let input = weights(5, 3);
        for window_size in [1, 2, 3, 5, 8] {
            let windows = make_windows(&input, window_size);
            assert_eq!(stitch_windows(&windows, input.width), input);
        }
    }
}
