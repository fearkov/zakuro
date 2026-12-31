//! picks the frames that get shown, so a display or a driver that holds them back doesn't slow the game

use std::time::{Duration, Instant};

use zakuro_gpu::Waited;

use crate::FRAME_TIME;

/// frames that may go unshown in a row while catching up
const MAX_SKIPPED: u32 = 4;
/// frames shown w/o being held back b4 a presenter that did it is given another try
const REMEMBERED: u32 = 60;

pub struct Pacing {
    /// when the presenter was last done w/ a frame
    last: Instant,
    /// how far apart it lets frames through, learned from the ones it held back, zero if it takes them all right away
    /// NVIDIA's driver lets 30 a second through on battery say, whatever the present mode
    apart: Duration,
    /// frames left to show b4 that's forgotten, to notice when the limit is gone
    remembered: u32,
    /// how far apart the last two were if the last one got held back, zero if it didn't
    held: Duration,
    /// how long showing one takes lately, w/o what it waits for
    work: Duration,
    /// frames in a row not shown while catching up
    skipped: u32,
    /// when fast forward shows its next frame, on a grid at the console's frame rate
    next: Instant,
}

impl Pacing {
    pub fn new(now: Instant) -> Pacing {
        Pacing { last: now, apart: Duration::ZERO, remembered: 0, held: Duration::ZERO, work: Duration::ZERO, skipped: 0, next: now }
    }

    /// does a frame that's behind the schedule get shown, a few in a row at most don't
    /// not if the presenter would hold it back, one that waits for the display is taken to do that
    /// to what comes sooner than a frame after the last, a game that can't keep up comes later and shows all its frames
    pub fn shows_late(&mut self, now: Instant, waits: bool) -> bool {
        let apart = if waits { self.apart().max(FRAME_TIME) } else { self.apart() };
        let shows = now >= self.last + apart || self.skipped >= MAX_SKIPPED;
        if !shows {
            self.skipped += 1;
        }
        shows
    }

    /// does a frame get shown in fast forward, at the console's frame rate or as fast as showing them goes if that's slower
    pub fn shows_fast(&self, now: Instant) -> bool {
        now >= self.next.max(self.last + self.apart())
    }

    /// how far apart frames get shown when the game's in a hurry, so showing them takes a fifth of the time at most
    fn apart(&self) -> Duration {
        self.apart.max(self.work * 4)
    }

    /// a frame just got shown, it took this long and waited for that
    pub fn shown(&mut self, now: Instant, took: Duration, waited: Waited) {
        self.work = (self.work * 7 + took.saturating_sub(waited.gpu + waited.display)) / 8;
        let since = now - self.last;
        // a frame behind the GPU's work isn't held back, the ones after it would wait for that work too if it went unshown
        if waited.gpu < Duration::from_millis(1) && waited.display > since / 6 {
            // twice in a row and as far apart, or it was just one slow present
            if since.abs_diff(self.held) < since / 8 {
                self.apart = since.min(FRAME_TIME * (MAX_SKIPPED + 1));
                self.remembered = REMEMBERED;
            }
            self.held = since;
        } else {
            self.held = Duration::ZERO;
            self.remembered = self.remembered.saturating_sub(1);
            if self.remembered == 0 {
                self.apart = Duration::ZERO;
            }
        }
        self.last = now;
        self.skipped = 0;
        // the next one a frame later, or right away after falling behind, at the console's rate on average
        self.next = (self.next + FRAME_TIME).max(now - FRAME_TIME);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CATCH_UP_LIMIT;

    const fn ms(ms: u64) -> Duration {
        Duration::from_millis(ms)
    }

    const THIRTY: Duration = Duration::from_micros(33_333);
    const SIXTY: Duration = Duration::from_micros(16_667);

    /// a presenter, given when a frame comes it says when it's through w/ it
    type Presenter = Box<dyn FnMut(Duration) -> Duration>;

    /// how the game and the computer go
    #[derive(Clone, Copy, Default)]
    struct Run {
        /// what emulating a frame takes, and what showing one does
        work: Duration,
        showing: Duration,
        /// the presenter waits for the display
        waits: bool,
        fast: bool,
        /// the presenter waits for the GPU and not the display
        gpu: bool,
    }

    /// takes any frame right away
    fn prompt() -> Presenter {
        Box::new(|now| now)
    }

    /// takes one frame each slot, till the limit is gone if it goes
    fn limited(slot: Duration, gone: Duration) -> Presenter {
        let mut free = Duration::ZERO;
        Box::new(move |now| {
            let done = if now < gone { now.max(free) } else { now };
            free = done + slot;
            done
        })
    }

    /// a display w/ room for so many frames waiting for their turn
    fn display(refresh: Duration, room: u32) -> Presenter {
        let mut turn = Duration::ZERO;
        Box::new(move |now| {
            let done = now.max(turn.saturating_sub(refresh * room));
            let vblank = refresh * (done.as_nanos() / refresh.as_nanos() + 1) as u32;
            turn = vblank.max(turn + refresh);
            done
        })
    }

    /// frames emulated and shown a second over ten seconds, going like step does
    fn run(Run { work, showing, waits, fast, gpu }: Run, mut presenter: Presenter) -> (u32, u32) {
        let start = Instant::now();
        let mut pacing = Pacing::new(start);
        let (mut now, mut next_frame) = (Duration::ZERO, Duration::ZERO);
        let (mut frames, mut shown) = (0, 0);
        while now < Duration::from_secs(10) {
            if now > next_frame + CATCH_UP_LIMIT {
                next_frame = now;
            }
            now += work;
            frames += 1;
            next_frame = if fast { now } else { next_frame + FRAME_TIME };
            let shows = if fast { pacing.shows_fast(start + now) } else { now <= next_frame || pacing.shows_late(start + now, waits) };
            if shows {
                let ready = now + showing;
                let done = presenter(ready);
                let waited = done - ready;
                let waited = if gpu { Waited { gpu: waited, ..Waited::default() } } else { Waited { display: waited, ..Waited::default() } };
                pacing.shown(start + done, done - now, waited);
                now = done;
                shown += 1;
            }
            now = now.max(next_frame);
        }
        (frames / 10, shown / 10)
    }

    #[test]
    fn a_presenter_that_holds_frames_back_does_not_slow_the_game() {
        for work in [ms(2), ms(5), ms(10), ms(14)] {
            let game = Run { work, ..Run::default() };
            assert_eq!(run(game, prompt()), (59, 59), "{work:?} a frame");
            let (frames, shown) = run(game, limited(THIRTY, Duration::MAX));
            assert!(frames == 59 && (27..=30).contains(&shown), "{work:?} a frame, {frames} emulated and {shown} shown");
            for room in 0..3 {
                let game = Run { waits: true, ..game };
                let (frames, shown) = run(game, display(SIXTY, room));
                assert!(frames == 59 && shown >= 58, "{work:?} a frame w/ room for {room}, {frames} emulated and {shown} shown");
                let (frames, shown) = run(game, display(THIRTY, room));
                assert!(frames == 59 && shown >= 27, "{work:?} a frame at 30 Hz w/ room for {room}, {frames} emulated and {shown} shown");
            }
        }
    }

    /// it used to show a fifth of its frames when the display was waited for
    #[test]
    fn a_game_too_slow_to_keep_up_shows_what_it_can() {
        for (work, frames) in [(ms(20), 50), (ms(25), 40), (ms(40), 25)] {
            let game = Run { work, ..Run::default() };
            assert_eq!(run(game, prompt()), (frames, frames), "{work:?} a frame");
            for room in 0..3 {
                assert_eq!(run(Run { waits: true, ..game }, display(SIXTY, room)), (frames, frames), "{work:?} a frame w/ room for {room}");
            }
        }
        let game = Run { work: ms(20), ..Run::default() };
        let (frames, shown) = run(game, limited(THIRTY, Duration::MAX));
        assert!(frames >= 49 && shown >= 24, "{frames} emulated and {shown} shown");
        // a GPU that takes its time w/ each frame would do that for the ones left unshown too
        assert_eq!(run(Run { work: ms(5), gpu: true, ..Run::default() }, limited(THIRTY, Duration::MAX)), (30, 30));
    }

    #[test]
    fn showing_that_takes_a_lot_of_work_does_not_slow_the_game_much() {
        let game = Run { work: ms(12), showing: ms(6), ..Run::default() };
        for (game, presenter) in [(game, prompt()), (Run { waits: true, ..game }, display(SIXTY, 1))] {
            let (frames, shown) = run(game, presenter);
            assert!(frames == 59 && shown >= 40, "{frames} emulated and {shown} shown");
        }
        let (frames, shown) = run(Run { work: ms(3), fast: true, showing: ms(8), ..Run::default() }, prompt());
        assert!(frames > 333 * 4 / 5 - 10 && shown >= 20, "{frames} emulated and {shown} shown");
    }

    #[test]
    fn fast_forward_does_not_wait_for_the_presenter() {
        let game = Run { work: ms(3), fast: true, ..Run::default() };
        let (free, shown) = run(game, prompt());
        assert!(free > 300 && (58..=60).contains(&shown), "{free} emulated and {shown} shown");
        for presenter in [limited(THIRTY, Duration::MAX), display(THIRTY, 1), display(ms(20), 1), display(SIXTY, 1)] {
            let (frames, shown) = run(game, presenter);
            assert!(frames > free * 9 / 10 && shown >= 27, "{frames} emulated and {shown} shown, {free} w/ nothing to wait for");
        }
    }

    #[test]
    fn a_limit_that_goes_away_is_forgotten() {
        let (frames, shown) = run(Run { work: ms(5), ..Run::default() }, limited(THIRTY, Duration::from_secs(5)));
        assert!(frames == 59 && (43..=46).contains(&shown), "{frames} emulated and {shown} shown");
        // a slow present now and then isn't one, and neither is one that always takes a bit
        let mut count = 0;
        let slow = move |now| {
            count += 1;
            now + if count % 100 == 0 { ms(60) } else { ms(2) }
        };
        let (frames, shown) = run(Run { work: ms(20), ..Run::default() }, Box::new(slow));
        assert!(frames == shown && shown >= 44, "{frames} emulated and {shown} shown");
    }
}
