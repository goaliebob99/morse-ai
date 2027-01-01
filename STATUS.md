# Development status

Read this first in every new session. It records what exists, what was measured and what is next, so nothing is built twice.
Version 0.19, 31 December 2026. Previous version: 0.18 (kept in `previous_version`).

## Signal path

FTDX10 (500 Hz filter) -> station audio wiring (an SCU-17 is owned; whether it is in this path is not confirmed) -> Dante -> VB-CABLE
-> Windows input "CABLE Output" (device 4) -> this program. Each file in `archive` names the device, sound system and sample rate
actually used. Not yet known from the real PC: the sample rate and bit depth through Dante and VB-CABLE, and the clock error.
The program resamples once, to 8000 Hz, then works at 250 Hz complex around each signal.

## What SNR means here

Every figure is **key-down signal power against white noise in 2500 Hz, before the receive filter**. Measured from the test audio itself:
asked for -5.0, found -4.9. In a 500 Hz filter (equivalent noise bandwidth 505 Hz) the same signal reads 7.0 dB higher. Averaged over
the whole sending instead of key-down it reads 3.5 dB lower. The live figure in the recordings agreed within 0.5 dB on
simulated signals; on the air, AGC, noise reduction and neighbours will disturb it.

## Approved order of work

| # | Item | State |
|---|---|---|
| 1 | Preserve program and network | Done. `previous_version`, and the network registry takes in the working network on first start |
| 2 | Stop unsafe self-training | Done. Clips have kinds; own copy is never truth; `--learn` and `study` no longer change the network |
| 3 | Original audio, reliable input | Done and proven on the real PC (110 minutes, no interruptions). Stores one channel instead of eight copies. WASAPI exclusive mode not built |
| 4 | Separate training, validation, benchmark | Done for simulated signals. No independently verified off-air set exists yet |
| 5 | Verify SNR | Done, see above |
| 6 | Recover suppressed copy | Done, see below |
| 7 | Model versions, rollback, shadow test | Done. Shadow test reads recordings, not live audio |
| 8 | Combine repeated transmissions | Done for a station's own call and its name and number (`combine.py`). Callers' calls and other text not yet |
| 9 | Correction screen, verified transcripts | **Next.** `learn clip.wav "TEXT"` exists for single clips |
| 10 | Resume controlled training | Possible now (`listen --master`, `master`): simulated signals in real static. Real clips wait for 9 |
| 11 | Second, non-neural decoder | Not started |
| 12 | 60 WPM and very weak signals | Causes partly known, see below |
| 13 | Modes, GPU temperature and limits | Not started |
| 14 | Test against human operators and other decoders | Not started |

Also already working and not to be rebuilt: neural decoder, GPU use, several signals at once, pass-band and ghost handling, callsign and grid
judge with evidence, 60+ contest exchanges, prompts beside N1MM, live window, receive-only operation.

## Benchmark (frozen set, `python bench.py benchmark`)

42,097 random letters, 25 clips a cell, network m1 (sha256 803982bba800), through a simulated 500 Hz filter. Letters right:

| SNR | 10 WPM | 15 WPM | 20 WPM | 25 WPM | 30 WPM | 40 WPM | 60 WPM | all |
|---|---|---|---|---|---|---|---|---|
| 20 dB | 99.6% | 100.0% | 100.0% | 99.7% | 99.7% | 99.7% | 42.1% | 91.6% |
| 0 dB | 99.7% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 57.9% | 93.9% |
| -5 dB | 100.0% | 100.0% | 100.0% | 99.4% | 99.9% | 99.3% | 18.1% | 88.1% |
| -8 dB | 99.0% | 99.6% | 98.7% | 96.9% | 94.9% | 87.9% | 3.0% | 83.0% |
| -10 dB | 97.6% | 95.7% | 90.8% | 86.9% | 83.3% | 68.6% | 2.2% | 74.8% |
| -12 dB | 91.0% | 82.2% | 75.8% | 63.6% | 55.5% | 39.3% | 1.9% | 58.5% |
| -15 dB | 38.2% | 34.5% | 25.1% | 20.0% | 12.5% | 3.9% | 0.3% | 19.3% |
| -18 dB | 4.1% | 3.4% | 3.1% | 1.8% | 1.2% | 0.0% | 0.0% | 1.9% |

Letters shown wrong or invented at -10, -12 and -15 dB (all speeds): 9%, 20%, 26%. Not shown: 17%, 22%, 55%.
Callsigns in CQs sent twice, confirmed: 83% at 0 and -5 dB, 57% at -8 dB, 14% at -10 dB (these include 60 WPM). False confirmed calls: none.
Noise only, 40 minutes: no false letters. Letters appear 2.2 s after they are sent.
Confidence is honest: letters rated 90-100% were right 99% of the time, 70-80% 78%, 50-60% 58%, 30-40% 41%.

### Change in version 15: the rule that hid weak signals

The old rule dropped a whole 12-second window unless its average letter was more likely right than wrong. The new one wants two letters
with some weight. Same signals, same network, 10 to 40 WPM:

| SNR | Right before | Right now | Wrong before | Wrong now |
|---|---|---|---|---|
| -5 dB and up (quick check only) | same | same | same | same |
| -8 dB | 96.1% | 96.1% | 2.9% | 2.9% |
| -10 dB | 86.5% | 87.1% | 9.2% | 9.5% |
| -12 dB | 61.7% | 67.9% | 16.1% | 23.2% |
| -15 dB | 4.4% | 22.4% | 1.6% | 30.1% |
| -18 dB | 0.0% | 2.3% | 0.0% | 4.1% |

The cost is more wrong letters below -10 dB. They are marked uncertain, cannot confirm a callsign, and `--show probable` hides them.
On 10 minutes of real band noise from this station the new rule added one letter.

### Change in version 15: practice labels

Share of the program's confident passages with a wrong letter: 14.5% before, 2.1% when only whole words are kept (hard signals: 21%, 3.4%).

## First real test (CWT, 20 m, 30 Dec 2026, 19:00 UTC, AGC slow)

The audio path, from the recordings: "CABLE Output", MME, 44,100 Hz, 8 channels of which one carries audio (the second is the same but for
dither, six are empty), 16-bit in effect, peaks about -30 dBFS, no overloads or interruptions, clock error under 15 ppm. Main pass band
about 475-560 to 845-940 Hz (6 dB down).

Truth: 16 stations that repeated their call or exchange until it was beyond doubt (`JACK 48` twelve times, `TOM 1993` also in that morning's
log). 314 such pieces were found again in the live-style copy, 2235 letters. No person who reads code has checked them. Pieces so badly
copied that they were not recognised are not counted, so the true figure is somewhat lower.

| Measure | Result |
|---|---|
| Letters right, 1 s look-ahead (contest mode) | 89.0% |
| Letters right, 2 s look-ahead | 88.9%, so no gain |
| Pieces copied perfectly | 59% |

What the errors depend on (283 or fewer pieces, each read alone, small network 91.9%):

| Condition | Letters right |
|---|---|
| Nothing within 100 Hz stronger than -12 dB | 94% |
| Neighbour within 100 Hz, 6 to 12 dB weaker | 86% |
| Neighbour within 100 Hz, up to 6 dB weaker | 71% (10 pieces) |
| Weak against the noise | 62% (19 pieces) |

The larger network from the PC (3.2 h of training, 1712 steps) read 92.5% against 91.9%: about even, very early in its training.
Middle speed 36 WPM.

## Version 18: practice signals that sound like the band

Why training had stopped helping, found from the recordings: after its warm-up `master` used only signals of -16 to -4 dB, one station
at a time. Real contest signals here are mostly 0 to +20 dB, take turns on one pitch at levels 10 to 30 dB apart, fade 10 dB inside a word and run
30 to 40 WPM. New generator `band_clip`; old networks score about 91% on its strong signals (99% on the old exam) and make the same mistakes on it
as on the air (`PET 3291`, `BRUC`: an E lost before a gap).

Trial, m1, 1500 steps of 32, only the practice differing: real contests 94.6% -> 95.5% (new; 95% range of gain +0.3 to +1.7) and 94.1% (old).

m11 then trained 1 h on a CPU (about 1950 steps of 16) = the network shipped as `morse_model.pt` in version 18:

| Test | m4 | m11 | shipped |
|---|---|---|---|
| Real-air exam, letters, 521 pieces read alone | not run in this form | 95.6% | 96.7% |
| of which weak or crowded (85) | | 84.1% | 87.1% |
| Whole program, evening CWT, 81 pieces | 92.2% | 92.2% | 94.7% (over m4: +0.2 to +5.6) |
| Random text in hiss, -10 / -12 dB, 32 clips | | 88.9 / 72.1% | about 1 point lower |
| Simulated CQ WW, -9 dB, 16 contacts | 16 right | not run | 16 right |
| First-time callers at -9 dB copied exactly, no list | 19 of 40 | not run | 24 of 40 |
| 10 min of noise and crackle, whole program | none | not run | no false letters |

Caution: the practice was designed after looking at these same recordings, so the next contest is the first fair test. The answer key was
corrected too: lead-in words (TU, TEST, 73) are no longer scored, because several had been assumed wrongly. Figures from before are lower for that reason.
Averaging the output of two networks frame by frame fails (their letters fall at different moments); do not retry without aligning.

## Second real test (CWT, 40 m, 31 Dec 2026, 03:00 UTC, network m4 in use)

48 minutes, 19 stations with known repeated texts (`realset2.py`), 252 pieces, 2138 letters. Same caution as above about truth.

**Networks through the whole program**, six stretches of 2.5 minutes, 79 pieces found by any of the three:

| Network | Letters right | Pieces perfect | Against m4 |
|---|---|---|---|
| m4 (4.4 h) | 94.1% | 75% | |
| m6 (5.4 h) | 93.5% | 75% | 72 same, 4 better, 3 worse: no difference shown |
| m1 | 90.9% | 65% | 3 better, 15 worse |

Each piece read alone (pieces found mostly by m1, which favours m1): m1 94.3, m2 92.4, m3 91.7, m4 93.6, m5 93.8, m6 93.8%.
So training past m4 gained on the exam but not on the air. More hours of the same training is not the way forward.

**Progression, 31 Dec (m4 to m13, up to 15.3 h).** The training exam rose from 88.7% (m4) to about 91.2% (m13). Real signals did not follow.
Each piece read alone, letters right, evening CWT / noon CWT: m1 94.3/91.9, m4 93.6/91.4, m6 93.8/89.0, m7 94.9/91.1, m8 94.8/91.1, m9 94.1/89.8,
m10 93.6/89.5, m11 94.9/91.8, m12 93.7/91.5, m13 93.5/90.7. Whole program, evening, 82 pieces: m4 90.9, m6 90.3, m11 90.9, m13 90.0, m1 89.5%;
every 95% range against m4 includes zero. Conclusion: the exam no longer predicts air performance. Change the practice signals and exam before more hours.

**Did copy improve during the evening?** Live copy of known pieces was about as good early as late. But the share of shown lines with a doubtful letter
fell from 54% (03:03 to 03:28) to 40% (03:28 to 03:51), which suits a band that thinned out. The network cannot change while listening.

**Lost at every retune.** Of 26 pieces missing entirely in a replay of version 16, 9 were thrown away because the dial moved, or the program was
stopped, before they were shown. Fixed in version 17: what is in the buffer is read out first. Replay of the hour with the real dial moves
(network m1): letters right 87.6% -> 90.5%, 9 pieces better, none worse, no new false confirmed call.

## Combining repeats (version 16)

Adds up the network's letter probabilities over copies of the same thing on the same pitch, within 4 minutes and until the radio is
retuned. Callsign lists are not used. A copy whose own sound contradicts the result is left out. The decoded text is never replaced:
the window and log say `PJWEF is W1WEF from 10 copies`, and such a call is at most "probable" until it is decoded letter for letter.
Exact copy of a repeated call or exchange (not single letters):

| Signals | One copy | Combined | Repaired | Spoiled |
|---|---|---|---|---|
| Real CWT, 296 pieces of known text | 76% | 86% | 31 | 0 |
| Simulated, -8 dB, 149 | 82% | 95% | 22 | 3 |
| Simulated, -10 dB, 133 | 51% | 80% | 39 | 1 |
| Simulated, -12 dB, 44 found | 14% | 25% | 6 | 1 |

Two stations one letter apart, taking turns on one pitch: 217 pieces, one right copy or fewer per level turned wrong (0, 1, 2, 1 at 0, -6, -9,
-11 dB). Stated chances above 90% were right about 9 times in 10 at -10 dB, so they are a little too confident. Below -12 dB few repeats
are recognised as repeats at all; that needs matching by sound before any letters are read.

Also in version 16: the first letters of a new signal are no longer lost at 1 s look-ahead (4 of 60 calls before, none now).

## Known limits

- 60 WPM: poor even on clean signals, so noise is not the cause. The network was trained on 9 to 42 WPM. Needs training, not filters.
- -15 dB: the network, given the whole signal at once, reads about 10 points more at 12 WPM than the live program does. Longer
  look-ahead and combining repeats are the next things to try.
- Real contest copy is worse than the simulation at the same strength: nearby stations, not noise, are the main cause on 20 m.
- Benchmark figures are simulated. Nothing says yet how it compares with an experienced operator.
- Clips and networks from before version 15 used the program's own copy. `master_progress.pt` on the PC was partly trained that way.
- Scores before version 15 (the "exam") used the program's own copy as truth for real signals and should not be quoted.

## Networks

| Name | What | Benchmark |
|---|---|---|
| m1 | best small network, 144 x 2, trained on simulated signals | above |
| m4 | 384 x 3, 4.4 h on the PC. shipped as `morse_model.pt` in version 17 | not run; two real contests above m1 |
| m5 to m13 | the same training up to 15.3 h | not clearly better than m4 on real signals; m11 best |
| shipped with v18 (367d8449057b; probably m14 on the PC) | m11 plus 1 h of the new practice | best so far on real signals |

On the PC, `python morse_ai.py models` is the authority.

## Likely words, v0.20 (`sense.py`, `words.txt`)

For bulletins and conversations, in `listen` only. Asked for by K9SAT, 31 Dec 2026. Each finished line is divided into words at the least total cost: how
common each word is, each space moved, each letter changed, and how much worse the sound fits. Rules, all of them checked in `test_sense.py`:

1. A letter above 0.9 confidence is never changed. Evidence: on ARLP052 75% of wrong letters were below it, against 5% of right ones.
2. Shorthand counts as words. Callsigns, reports, numbers, grids, names and places keep their letters.
3. Every piece made by moving a space must be a word. Scraps of one to three letters must be very common ones.
4. Letters are questioned only in a line that is at least 60% sense already. Two answers within 2 nats: left alone.
5. A letter broken in two (W as AT, O as MT) is rejoined only for common words.
6. Short words (under 4 letters) are never repaired by letter: on rough copy nearly all such guesses were wrong.

| Test, m19 | As heard | With likely words |
|---|---|---|
| W1AW ARLP052, whole words of 384 | 316 | 337 |
| Simulated hand-sent contacts, -4 dB, 325 words | 91.7% | 93.8% |
| The same at -10 dB | 68.6% | 74.5% |

The simulated contacts were written before any result was seen, but two rules were mended after the first look at them (WARM read as QRM, FROM as UR OM).
Straight Key Night, 1 Jan 2027 UTC, about 75 minutes of hand-sent contacts: about 130 words changed. There is no answer key. The rules were adjusted on these
recordings, so they are not an independent test. The next ones will be.
Not solved: senders whose letters break up (K6UWT), long words with two errors, and spaces inside a garbled stretch.

## Third real test: W1AW bulletin ARLP052 (40 m, 31 Dec 2026, 22:02 to 22:26 UTC)

First long plain text with a published answer key: 1832 letters and figures, 18 WPM, steady hand, deep slow fading. Lines at 658 Hz only.

| Network | Right | How |
|---|---|---|
| m19 | 96.2% | live copy on the PC, 2 s look-ahead |
| m17 | 95.7% | read here at a fixed pitch, 12 s windows |
| m11 | 95.1% | same |
| m14 | 95.0% | same |
| m4 | 94.5% | same |
| m1 | 93.6% | same |

Strength of each letter against errors (m17): above 0 dB in 2500 Hz 98.8% right, below -10 dB 91.1%. A fifth of the letters were below -10 dB and
held nearly half the errors. Most errors are single letters inside ordinary words. Next: use the sense of the words, as a listener does.

## To fix in 0.21 (seen while replaying the 31 Dec CWT for screenshots)

- The cut number 4T5T (TIM 4T5T, member 4050) is listed as a callsign, and as Confirmed after three hearings. In a contest, a word after a name that reads
  as a number with T for 0 should count as the exchange.
- SEND YOUR CALL stays up while the running station is already working somebody else.
- New command, `send`, asked for by K9SAT so that people can send in W1AW bulletins. `send --w1aw` finds the newest recording made during a bulletin
  (5, 8 and 11 pm Eastern, Monday to Friday, summer time allowed for), or `send --hours N` takes the last N hours. It zips the sound and `.json` files with
  `errors.txt`, adds a note (UTC start, frequency, radio, antenna, filter, state or grid, remarks), warns above 20 MB for email and 25 MB for GitHub, then opens the
  GitHub form and the folder holding the zip. The person presses Submit: nothing leaves the PC by itself, and no password or key is in the program.
  Update RECORDING_W1AW.md and README section 8 to use it.

## Log

- 31 Dec 2026, v0.20: likely words in `listen`; m19 supplied. Checks added: 16 sense.
- 31 Dec 2026, v0.19: new numbering, README.txt and CHANGELOG.txt in every release (`release.py` enforces it), `--version`, `--radio`. To do for sharing: installer, setup screen,
  slower and AMD cards, test on an Icom, a one-step command to zip recordings.
- 31 Dec 2026, v18: new practice signals and exam, real-air exam (`airtest.py`), `master --from`, `models air`. Checks added: 4 practice.
- 30 Dec 2026, v17: words in the buffer are shown before a retune or stop, in contest and listen modes; a call cut in half by the dial is not judged. Checks:
  56 callsign, 11 recorder, 7 registry, 7 combiner, 3 retune. Next for weak signals: training with close neighbours and fading as heard in the archive.
- 30 Dec 2026, v16: item 8. Checks: 56 callsign, 11 recorder, 7 registry, 7 combiner. Benchmark quick run and simulated contests unchanged.
- 30 Dec 2026, v15: items 1 to 7 above. Regression: 55 callsign and decoder checks, 10 recorder checks, 7 registry checks pass. Simulated CQ WW at
  -9 dB: 38 of 40 contacts right before and after, the one wrong exchange flagged. Fixed along the way: a crash in v14 contest mode (a call with a doubtful
  letter heard twice); `w5nn 19` taken for a callsign; a misread "TEST" (`T5T`) taken for the station calling CQ.
- 30 Dec 2026, v15 fixes from the first run on the real PC: a garbled word with a slash stopped contest mode; N1MM over multicast; a missing
  call list no longer stops the program. A fault in one line is now noted in `errors.txt` and skipped.
- 30 Dec 2026, v14: callsign and grid judge rebuilt. Weak-signal and audit baseline taken.


## Older measurements (moved from the README, made with earlier networks)

All of this is on simulated signals. SNR is key-down power against average noise in 2500 Hz.

**Against trained radiomen.** A 1968 US Navy study (Richards, DTIC AD0672893) tested Navy radiomen copying random
five-letter groups at 17 WPM in white noise. Same kind of test, converted to 2500 Hz:

| SNR | Navy radiomen | This decoder |
|---|---|---|
| -4.4 dB | about 93% | 100% |
| -6.1 dB | about 49% | 100% |
| -8 dB | not tested | 99.7% |
| -10 dB | not tested | 96% |
| -12 dB | not tested | 83% |

The study does not say exactly how it measured signal power, so treat the gap as approximate (a few dB either
way). It also found that the radiomen coped very well with atmospheric noise, and people are better than
this program at judging what an odd signal or a strange exchange must mean. Use `eartest` for your own answer.

**First-time copy of contest callers**, 22 to 30 WPM, 80 of each, with a list of 45,000 calls (1 caller in 10 not on it):

| SNR | Callsign, letters only | Callsign, with list | Wrong call shown | Number exchange |
|---|---|---|---|---|
| -6 dB | 98% | 99% | 1% | 100% |
| -8 dB | 80% | 94% | 6% | 98% |
| -10 dB | 36% | 70% | 18% | 84% |
| -12 dB | 2% | 15% | 21% | 68% |

Weak callers missing from the list are the main weak spot: at -8 dB it got 4 of 8. Check any call shown under 90%.

**Continuous random text at 20 WPM**, characters wrong. "Static" adds lightning crashes and a drifting noise floor.

| Look-ahead | Hiss -6 dB | Hiss -10 dB | Hiss -12 dB | Static -6 dB | Static -10 dB |
|---|---|---|---|---|---|
| 2 s (listen) | 0% | 7% | 23% | 4% | 15% |
| 1 s (contest) | 0% | 9% | 26% | 4% | 18% |

These tables were measured before the last training run, which raised the built-in exam from 80.9% to 84.9% (mostly crowded
bands, very fast and very slow sending, and false letters in heavy static) and left the figures above about the same.
A 500 Hz receive filter makes no real difference to accuracy.

When an operator runs words together, `listen` puts the spaces back where every piece is a known word or callsign:
`CQPOTAKD7LXK` is shown as `CQ POTA KD7LX K`. Lines holding nothing but dots (E, I, S, H, 5) are left out.

**First real contest (K9SAT, FTDX10, CWops mini-test, 30 December 2026, 6:00 to 7:40 am):** running stations repeat the same CQ, so their
copy can be checked. Of 176 CQs from four stations, 93% of letters were right and 68% of the CQs were perfect. By station it ranged
from 99 to 100% (KO4VW) down to 88% (K4TZ, N2RC). That was with the model from the day before.

Listening learns which pitches your receive filter lets through and ignores the rest. A strong signal can create a double of
itself at twice its pitch in the audio path, and two signals can create a buzz at their difference: these are now left out.

**Several stations in a 500 Hz filter** (simulated, letters right):

| Situation | Right |
|---|---|
| Answer 40 to 240 Hz off frequency, -4 dB / -8 dB | 99% / 97% |
| Second station sending at the same time, -4 dB / -8 dB | 99% / 94% |
| Two at once, 27 to 32 Hz apart, -4 dB | 99% |
| Six at once across the filter, -4 dB | 99% |
| Callsign only, right after a station 20 dB louder, -6 dB | 93% |
| Callsign only, -8 dB / -10 dB | 94% / 80% |

**First real recording (K9SAT, FTDX10, 10 minutes, 29 December 2026):** the only CW was VA4BDK calling CQ SKCC, and both calls were
copied. The model from that night also learned slow code with wide letter spacing (W1AW at 10 WPM: 70% errors down to 3% in
simulation) and to stay silent on pulses, data signals and carriers (false letters down by about three quarters).

Five minutes of pure noise gave no false letters. Not yet tested with a live N1MM. Handles about 9 to 42 WPM, A-Z, 0-9 and / ? . , =
