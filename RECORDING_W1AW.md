# Help train it: record a W1AW bulletin

The decoder learns best from real signals when it is known exactly what was sent. W1AW publishes the text of its bulletins, so your recording plus the date
and time gives both. Several people recording the same bulletin is welcome: each copy has different fading and noise.

## When and where

| | Eastern time, Monday to Friday | UTC in winter | UTC in summer |
|---|---|---|---|
| CW bulletin | 5 pm | 2200 | 2100 |
| CW bulletin | 8 pm | 0100 the next day | 0000 the next day |
| CW bulletin | 11 pm | 0400 the next day | 0300 the next day |

Frequencies in MHz: 1.8025, 3.5815, 7.0475, 14.0475, 18.0775, 21.0675, 28.0675, 50.350. Bulletins are sent at 18 WPM.

The schedule can change, so check [W1AW's own page](https://www.arrl.org/w1aw-operating-schedule) first.

## With Morse AI

1. Let Windows set the clock by itself: **Settings > Time & language > Date & time**.
2. Tune to W1AW in CW mode, with noise reduction off. A filter of about 500 Hz is ideal.
3. Start a minute early, with your own input number and radio:

   ```
   python morse_ai.py listen --device N --radio "Your radio"
   ```

4. Press **Ctrl+C** when the bulletin ends. The files are in the `archive` folder, already stamped with the UTC date and time.
5. Zip the last hour. This assumes the program is in `C:\morse`:

   ```
   Get-ChildItem C:\morse\archive\* -Include *.flac,*.wav,*.json | Where-Object LastWriteTime -gt (Get-Date).AddHours(-1) | Compress-Archive -DestinationPath C:\morse\w1aw.zip -Force
   ```

## With other software

1. Record as WAV or FLAC, **not MP3**, which throws away the weak detail that matters.
2. Name the file with the UTC start date and time, the frequency in MHz and your callsign: `20270105_220000Z_7.0475_K9SAT.wav`

## What to send with it

- UTC date and start time
- Frequency
- Radio, antenna and filter width
- Your state or grid
- Anything unusual, such as fading, interference or static

**Do not clean up or trim the audio.** Weak, fading and noisy copies are the most useful.

## Where to send it

- **GitHub:** [Send a recording](https://github.com/goaliebob99/morse-ai/issues/new/choose). The limit is 25 MB, and everything there is public.
- **Email:** k9sat@arrl.net, for files under about 20 MB.
- **Bigger files:** put the zip on Google Drive, Dropbox or similar, and send the link either way.

By sending a recording you agree that it may be used to train and test Morse AI, and that short pieces may be included with it.

## Hand-sent CW is wanted too

W1AW sends with perfect timing, so it teaches fading and noise, not human fists. Recordings of straight keys, bugs and paddles are just as welcome **if you
know what was sent**: your own practice off the air, or a contact you copied yourself. Send the text along with the recording.
