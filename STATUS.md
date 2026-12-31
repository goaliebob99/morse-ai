# Development status

Read this first in every new session. It records what exists, what was measured and what is next, so nothing is built twice.
Version 15, 30 December 2026. Previous version: 14 (kept in `previous_version`).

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
| 8 | Combine repeated transmissions | **Next** |
| 9 | Correction screen, verified transcripts | Not started. `learn clip.wav "TEXT"` exists for single clips |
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

On the PC, `python morse_ai.py models` is the authority.

## Log

- 30 Dec 2026, v15: items 1 to 7 above. Regression: 55 callsign and decoder checks, 10 recorder checks, 7 registry checks pass. Simulated CQ WW at
  -9 dB: 38 of 40 contacts right before and after, the one wrong exchange flagged. Fixed along the way: a crash in v14 contest mode (a call with a doubtful
  letter heard twice); `w5nn 19` taken for a callsign; a misread "TEST" (`T5T`) taken for the station calling CQ.
- 30 Dec 2026, v15 fixes from the first run on the real PC: a garbled word with a slash stopped contest mode; N1MM over multicast; a missing
  call list no longer stops the program. A fault in one line is now noted in `errors.txt` and skipped.
- 30 Dec 2026, v14: callsign and grid judge rebuilt. Weak-signal and audit baseline taken.
