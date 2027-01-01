(This guide belongs to version 0.20. CHANGELOG.txt lists what changed.)

MORSE AI
========

A Morse code (CW) reader for weak signals. It listens to your radio's audio, reads every CW signal
inside the receive filter at once, and shows the text, the callsigns and the contest exchanges on
screen. It was built so that someone who does not know code can follow a contest.

It is free, open source software for the ham radio community, by Robert Nemitz, K9SAT.

It never transmits. It has no transmit command. Your logger or your own key does all the sending.

Contents:

1. What you need
2. Installing
3. Connecting the radio
4. First run
5. Reading the screen
6. Using it with N1MM Logger+
7. Using it without N1MM
8. Sending recordings for analysis
9. Every command and option
10. Networks: testing, choosing and training
11. Callsign lists and your own settings
12. Letting it tune the radio
13. Files and folders
14. When something goes wrong
15. How good is it?
16. License


1. WHAT YOU NEED
================

- A Windows or Linux PC with Python 3.
- An NVIDIA graphics card. The network supplied was developed on an RTX 2070 Super (8 GB), which
  reads four signals in about 85 thousandths of a second. Other cards have not been tested. Without
  an NVIDIA card it runs on the processor, which may be too slow to keep up. The gpu command below
  tells you.
- AMD Radeon cards may work but have not been tried. The program uses PyTorch, and AMD supplies its
  own PyTorch for some recent cards (Radeon RX 7000 and 9000 series, some Ryzen AI processors). See
  section 2.
- The radio's receive audio reaching the PC, by USB, a sound card or a network audio system.
- Any radio with an audio output. So far it has only been used on the air with a Yaesu FTDX10. Icom,
  Elecraft, Kenwood and others should work, because the program only hears audio, but nobody has
  reported on them yet.
- Internet for the installation only. After that everything runs on your own PC, and nothing is sent
  anywhere.


2. INSTALLING
=============

Download the zip from https://github.com/goaliebob99/morse-ai/releases . The code on the main page
does not include the network, and cannot decode without it.

1. Install Python from python.org. Tick Add Python to PATH in the installer.
2. Make a folder, such as C:\morse. Unzip the program so that morse_ai.py is directly inside it.
   (The zip holds a folder called morse_ai; it is what is inside that folder that belongs in
   C:\morse.)
3. Open PowerShell and run these one at a time. The second is a large download.

    cd C:\morse
    pip install torch --index-url https://download.pytorch.org/whl/cu132
    pip install numpy scipy sounddevice soundfile
    python morse_ai.py gpu

The last command should name your graphics card. The time for one reading should be well below the
time it says live decoding needs.

- If it says CPU, update the NVIDIA driver. An older card may need another build: choose it at
  https://pytorch.org/get-started/locally/
- With an AMD card, untested: install AMD's PyTorch instead of the line above, from
  https://rocm.docs.amd.com/projects/radeon-ryzen/ . On Windows it needs Windows 11, Python 3.12 and
  a card on AMD's list. Then run gpu; it should name the card.
- Without a suitable card, use plain pip install torch.
- On Linux also run sudo apt install libportaudio2.

Check that it works, without a radio:

    python morse_ai.py decode example.wav

It should print CQ CQ DE W1AW W1AW K.

python morse_ai.py --version shows which version you have. CHANGELOG.txt says what changed.

Updating to a new version: stop the program, unzip the new files over the old ones, and carry on.
Your recordings, practice clips and saved networks are kept. The network in use is replaced by the
one in the zip; python morse_ai.py models shows both.


3. CONNECTING THE RADIO
=======================

The cable. Most recent radios have a sound card built in, so one USB cable to the PC is enough.
Windows then lists an input with a name like USB Audio CODEC. Older radios need an interface, or a
cable from the headphone, line or data output to a sound card input.

Radio settings

  Setting                              Use             Why
  ----------------------------------   -------------   ---------------------------------------------
  Mode                                 CW
  Noise reduction (NR, DNR)            Off             It erases weak code
  Noise blanker, notch, APF, contour   Off             They change the signal
  Receive filter                       About 500 Hz    It reads everything inside; wider hears more
                                                       stations
  CW pitch                             500 to 700 Hz   It searches 300 to 1200 Hz

Icom: in the menu, look for the USB or ACC/USB output settings (on many models under Set >
Connectors). Choose AF, not IF, and set the output level around the middle. Names differ between
models.

Windows settings. For that input, turn off audio enhancements and any noise suppression. Set the
level so that it never clips.

Find the input number:

    python morse_ai.py devices
    python morse_ai.py levels

devices lists the inputs. levels listens to each for a few seconds and shows which one has sound, a
tone or Morse. Run it with the radio on a CW signal. The examples below use --device 4; use your own
number.


4. FIRST RUN
============

    python morse_ai.py listen --device 4 --window

A page opens in your browser with a waterfall and the letters above it. Tune to a CW signal and text
should appear about 2.5 seconds behind. Press Ctrl+C in the PowerShell window to stop. Closing the
browser page does not stop it; open http://127.0.0.1:8073/ to get it back.

To watch from another computer or a phone at home, use --share-window instead of --window and open
the address it prints. Anyone on your home network can then see it.


5. READING THE SCREEN
=====================

Letters

- UPPERCASE is confident. lowercase is a best guess.
- On the waterfall, grey letters are first guesses and may change. They turn white when settled.
- Each line in the text window gives the time, the pitch in Hz and what was sent. Two stations at
  different pitches get separate lines.
- When you turn the dial, it first shows what it had already heard. The last word may be cut short.

Likely words. In listen, a doubtful word is read a second time by its sense, as a person would. In
the window the likely words are underlined, with heard: and the original copy below them. In the
text window the original comes first, then a line marked likely:.

- It moves loose spaces (KEY ING, BUTHVE A BUG) and repairs a letter only where the decoder itself
  was in doubt.
- CW shorthand such as ES, UR, FB, TNX and HNY counts as words, so it is not turned into English.
- Letters in callsigns, signal reports, numbers, grids, and words after NAME, OP or QTH are never
  changed. A callsign may have a gap in it closed.
- A line that is mostly unreadable, a word with two likely answers, and an odd word sent twice are
  left as heard.
- It is still a guess. Look at the heard: line when it matters.
- It is never used in contest, and recordings keep only what was heard. --no-repair turns it off.

Callsigns are judged separately from the text, which is always shown exactly as decoded.

  Verdict       Meaning
  -----------   ----------------------------------------------------
  Confirmed     Strong evidence, and normally decoded at least twice
  Probable      Good evidence, not repeated yet
  Unconfirmed   Possible, incomplete, or could be read two ways

- (W2IKU maybe W2KF) offers a second reading. If it matters, ask the station to repeat.
- PJWEF is W1WEF from 10 copies means it combined several transmissions of the same thing.
- In the live window, select an entry to see the evidence. The menu at the top sets how strict it
  is.

In a contest the large line tells you what to do next: WAIT, SEND YOUR CALL (F4), THEY ANSWERED YOU
(F2) or ASK AGAIN (F8). It assumes N1MM's usual function keys. The program never presses anything
itself.


6. USING IT WITH N1MM LOGGER+
=============================

N1MM does the sending and logging, and tells this program the frequency.

In N1MM: Config > Configure Ports > Broadcast Data. Tick Radio, Contacts and External Callsign
Lookup, and give each one this address:

  Where this program runs   Address to enter in N1MM
  -----------------------   ---------------------------------------------------------------------
  Same PC as N1MM           127.0.0.1:12060
  Another PC                that PC's own address, such as 192.168.1.50:12060, or 224.0.0.1:12060

On another PC, enter the address of the decoder PC, not of the N1MM PC, and allow Python through
Windows Firewall on private networks.

Check it:

    python morse_ai.py n1mm

Turn the dial. The frequencies should appear.

Run it:

    python morse_ai.py contest --call K9SAT --n1mm --device 4 --window --contest cwt

Use your own callsign, and the contest's short name from python morse_ai.py contests. Without
--contest it goes by what follows CQ. Many contests only send CQ TEST, so naming it is better.

For ordinary listening with N1MM supplying the frequency:

    python morse_ai.py listen --n1mm --device 4 --window


7. USING IT WITHOUT N1MM
========================

    python morse_ai.py contest --call K9SAT --device 4 --window --contest cwt --sent "DAVE AZ" --band 20m

It then keeps its own contest_log.csv and contest_log.adi. For this it must hear your own sidetone
in the audio. --sent is the exchange you send: 05, "DAVE AZ", or serial for a running number.


8. SENDING RECORDINGS FOR ANALYSIS
==================================

While it listens, the program keeps the original audio in the archive folder, before any processing.
Those recordings are the best way to improve it, above all from other radios, antennas and kinds of
sending.

Most wanted: recordings where it is known exactly what was sent. W1AW bulletins are ideal, because
their text is published. Step-by-step instructions:
https://github.com/goaliebob99/morse-ai/blob/main/RECORDING_W1AW.md

What is in them: five-minute sound files (.flac, or .wav if soundfile is not installed), each with a
.json file beside it. The .json holds the time, the frequency if known, the input's name, the
network used, and what was decoded. It is receiver audio only. It does not record your microphone,
unless you chose the microphone as the input.

File names use UTC, not local time. 20261231_030343Z is 31 December 2026, 03:03:43 UTC, which was
the evening of 30 December in Arizona.

Steps

1. Stop the program with Ctrl+C, so the last file is finished.
2. Zip what you want to send, in PowerShell.

   The last 15 minutes, which is small enough for GitHub and most email:

       Get-ChildItem C:\morse\archive\* -Include *.flac,*.wav,*.json | Where-Object LastWriteTime -gt (Get-Date).AddMinutes(-15) | Compress-Archive -DestinationPath C:\morse\recordings.zip -Force

   Everything from the last 2 hours:

       Get-ChildItem C:\morse\archive\* -Include *.flac,*.wav,*.json | Where-Object LastWriteTime -gt (Get-Date).AddHours(-2) | Compress-Archive -DestinationPath C:\morse\recordings.zip -Force

   One UTC date:

       Compress-Archive C:\morse\archive\20270101_* C:\morse\recordings.zip -Force

   One UTC hour (here 03:00 to 03:59):

       Compress-Archive C:\morse\archive\20261231_03* C:\morse\recordings.zip -Force

3. Add C:\morse\errors.txt if there is one.
4. Send it one of these ways:
   - GitHub: open https://github.com/goaliebob99/morse-ai/issues/new/choose and pick Send a
     recording. You need a free GitHub account. The limit is 25 MB, and everything you post there is
     public.
   - Email: k9sat@arrl.net. Many mail services refuse anything over about 20 MB.
   - Larger files: put the zip on Google Drive, Dropbox or similar, and send the link either way.
5. Include a note giving:
   - radio model, filter width, and whether noise reduction was on
   - how the audio reaches the PC
   - your callsign, the band, and the contest or kind of operating
   - what went wrong, and about when (say whether the time is local or UTC)
   - what was really sent, if you know. This is the most useful thing of all. Even one line helps:
     0312Z, 7.031, K5OT sent TEST K5OT, it showed TEST K5O

An hour is roughly 40 to 130 MB as .flac, depending on the sound card. For a problem, the ten
minutes around it are plenty.

Recordings are used to train, test and improve the decoder. Short pieces may be included with the
program as part of its test, so send only what you are happy to share.

Always send the .flac and .json files together. Do not convert the audio to MP3, which throws away
the weak detail that matters.


9. EVERY COMMAND AND OPTION
===========================

Every command is typed as python morse_ai.py COMMAND options. Add --help to any of them for a short
reminder. All of them also take --model FILE, to use a network file other than morse_model.pt.

Everyday commands at a glance
-----------------------------

  Command               What it does
  -------------------   -------------------------------------------
  listen                Reads everything it hears
  contest               Follows a contest and its exchanges
  devices               Lists the audio inputs
  levels                Finds which input has the radio on it
  gpu                   Shows the graphics card and its speed
  n1mm                  Checks the link to N1MM
  contests              Lists the contests and exchanges it knows
  bands                 Lists the built-in CW frequencies
  models                Lists, tests and switches networks
  master                Trains a better network
  decode                Reads a recording
  classify              Explains why a word is taken for a callsign
  eartest               Your ears against the decoder
  simulate              Makes a test recording
  train, learn, study   Older and special training

Options shared by listen and contest
------------------------------------

Sound and screen

  Option            Meaning                                                   If left out
  ---------------   -------------------------------------------------------   ----------------------
  --device N        Audio input, by number or name from devices               Windows' default input
  --window          Live waterfall and letters in your browser                text only
  --share-window    The same, and other computers at home can open it         this PC only
  --window-port N   Port for that page                                        8073
  --filter HZ       Your radio's receive filter width. Noted in the           500
                    recordings; used when scanning

Finding and reading signals

  Option            Meaning                                              If left out
  ---------------   --------------------------------------------------   ---------------------------
  --tone HZ         Read only this pitch, such as 650                    searches
  --low HZ          Lowest pitch searched                                300
  --high HZ         Highest pitch searched                               1200
  --delay SEC       How far behind the text runs. Longer is more         2 (listen), 1 (contest)
                    accurate
  --show probable   Hides the weakest guesses                            uncertain: shows everything
  --no-combine      Does not combine repeats from one station            combines

Frequency

  Option              Meaning                                                            If left out
  -----------------   ----------------------------------------------------------------   -----------
  --n1mm              Takes the frequency from N1MM Logger+                              off
  --n1mm-port N       Port N1MM sends to                                                 12060
  --n1mm-group ADDR   Multicast address N1MM sends to                                    224.0.0.1
  --rig ADDR          Takes the frequency from Hamlib's rigctld, usually                 off
                      localhost:4532

Callsigns

  Option                Meaning                                         If left out
  -------------------   ---------------------------------------------   ----------------------------
  --sensitivity LEVEL   aggressive, balanced or strict: how readily     balanced
                        callsigns are accepted
  --lists FOLDER        Folder of callsign lists                        callsigns beside the program
  --calls FILE          A callsign list, such as MASTER.SCP             N1MM's own, if installed
  --patterns FILE       A callsign pattern list, patt3ch.lst            none
  --watch CALLS         Calls to look out for: a file, or K1ABC,W1AW.   none
                        One hearing is enough for these
  --config FILE         Your own thresholds (section 11)                built in
  --explain             Prints the evidence behind each verdict         off

Keeping records

  Option             Meaning                                              If left out
  ----------------   --------------------------------------------------   --------------------------
  --archive FOLDER   Where the original audio is kept                     archive beside the program
  --archive-gb N     Most space the recordings may take                   40
  --radio "NAME"     Your radio, noted in the recordings, such as         not stated
                     --radio "Icom IC-7300"
  --no-archive       Does not record the audio                            records
  --raw FILE         Also saves every decoded character with its          off
                     confidence
  --spots FILE       Also saves confirmed stations: time, call, kHz,      off
                     pitch

listen: read everything it hears
--------------------------------

All the shared options, and:

  Option               Meaning                                                        If left out
  ------------------   ------------------------------------------------------------   --------------
  --log FILE           Adds the text to a file as well                                off
  --single             Follows one station only, without likely words                 reads them all
  --no-repair          Shows only what was heard, without likely words for doubtful   repairs
                       ones
  --record FILE.wav    Also saves a small copy of the audio                           off
  --record-minutes N   Length of that copy                                            10
  --collect            Saves short clips for the master command                       off
  --learn              Same as --collect. It no longer trains on its own copy         off
  --folder FOLDER      Where those clips go                                           heard
  --master             Trains at full power as well, only while CW is coming in       off
  --hours N            Training time for --master; pauses do not count                10
  --improve            With --master: improves the network in use rather than         off
                       starting a bigger one
  --scan WHAT          Tunes the radio by itself (section 12). Needs --rig            off
  --scan-step HZ       Distance between stops when scanning                           400
  --stay SEC           Longest time on one station when scanning                      180
  --dwell SEC          Time without Morse before moving on                            12

contest: follow a contest
-------------------------

All the shared options, and:

  Option           Meaning                                                   If left out
  --------------   -------------------------------------------------------   -----------------------
  --call CALL      Your callsign. Required
  --contest NAME   Which exchange to expect, from the contests list          goes by what follows CQ
  --sent TEXT      The exchange you send: 05, "DAVE AZ" or serial. For use   none
                   without N1MM
  --numbers        Every exchange in this contest is a number, as in CQ WW   off
                   or WPX
  --history FILE   An N1MM call history file. Warns when a name or number    none
                   does not match it
  --band BAND      Band for the log when nothing supplies the frequency,     none
                   such as 20m
  --log NAME       Name for its own log, without extension                   contest_log
  --wav FILE       Practises on a recording instead of live audio            live

Setup and checking
------------------

  Command    Options
  --------   ---------------------------------------------------------------------------------------
  devices    none
  levels     --seconds N: time on each input (4). --all: tries every Windows sound system, not just
             the usual one
  gpu        none
  n1mm       --seconds N: how long to listen (30). --n1mm-port and --n1mm-group as above
  contests   none
  bands      none

decode FILE: read a recording
-----------------------------

python morse_ai.py decode recording.wav reads a .wav or .flac file. It takes --tone, --low, --high
and --delay as above.

To watch a recording at real speed with the contest display: python morse_ai.py contest --call K9SAT
--wav recording.wav --window

classify "TEXT": why is that a callsign?
----------------------------------------

python morse_ai.py classify "CQ DE PA75HV PA75HV" shows how the rules treat some text. Each pair of
quotes is one transmission. --contest NAME judges it as part of that contest. It also takes
--sensitivity, --lists, --calls, --patterns, --watch and --config.

eartest: your ears against the decoder
--------------------------------------

It plays weak signals, you type what you hear, and it scores you both.

  Option                   Meaning                                              If left out
  ----------------------   --------------------------------------------------   -------------
  --snr LIST               Signal levels in dB. Lower is weaker                 -4,-7,-10,-12
  --wpm N                  Speed                                                22
  --count N                How many signals                                     20
  --groups                 Random five-letter groups instead of contest calls   off
  --device N               Output for the sound                                 default
  --tone HZ                Pitch                                                600
  --seed N                 Same number, same test again                         random
  --low, --high, --delay   As for listen

simulate "TEXT" FILE.wav: make a test recording
-----------------------------------------------

  Option                   Meaning                                     If left out
  ----------------------   -----------------------------------------   -----------
  --snr DB                 Strength against the noise                  -8
  --wpm N                  Speed                                       20
  --fade DB                Fading depth; try 4                         0
  --qrm                    Adds an equally strong station 80 Hz away   off
  --tone HZ                Pitch                                       650
  --seed N                 Same number, same recording again           random
  --low, --high, --delay   Accepted, but make no difference here

models: list, test and switch networks
--------------------------------------

  Command                  What it does
  ----------------------   -------------------------------------------------------------------------
  models or models list    Every saved network. > marks the one in use
  models air               Scores every network on real contest recordings. Add names to score only
                           those: models air m14 m17
  models test m17          Full test against the one in use, on simulated signals
  models shadow m17 FILE   Shows what both read on your own recording
  models use m17           Switches. Only works if it passed models test
  models rollback          Goes back to the one before

--quick makes test shorter, but that does not count as a pass. --force makes use switch without a
pass. --low and --high set the pitch range for shadow; --tone and --delay are accepted but make no
difference here.

master: train a better network
------------------------------

python morse_ai.py master --from m14 --hours 9 (section 10 explains it)

  Option                   Meaning                                        If left out
  ----------------------   --------------------------------------------   --------------------------
  --from NAME              Carries on from this saved network.            a new network from nothing
                           Recommended
  --hours N                How long to train this time                    10
  --every N                Minutes between exams                          20
  --improve                Keeps training the network in use, without     off
                           naming it
  --fresh                  Ignores earlier progress and starts over       carries on
  --follow                 Trains only while listen --collect is          trains all the time
                           receiving CW
  --folder FOLDER          Where practice clips are                       heard
  --hidden N, --layers N   Size of a new network: width and depth         384, 3
  --batch N                Signals per step                               chosen by testing the card
  --workers N              Processor helpers preparing signals            chosen
  --lr X                   Learning rate, for experts                     chosen
  --pseudo                 Experiment: also trains on the program's own   off
                           unverified copy. Not recommended

Older and special training
--------------------------

Each saves a candidate network and leaves the one in use alone.

  Command                 Meaning and options
  ---------------------   --------------------------------------------------------------------------
  learn clip.wav "TEXT"   Teaches it from a clip of 2 to 30 seconds whose text you know exactly.
                          --steps N (100). Also --tone, --low, --high, --delay
  train                   Simple training on simulated signals. --minutes N (60), --resume carries
                          on from the current network, --hidden N (144) size of a new one, --batch,
                          --workers, --lr, --seed. Use master instead
  study FILE              Trains on its own copy of recordings, mistakes included, so it is switched
                          off unless you add --experimental. --rounds N (3), --folder, --tone,
                          --low, --high, --delay


10. NETWORKS: TESTING, CHOOSING AND TRAINING
============================================

A network is a .pt file: what the program has learned. The one in use is morse_model.pt. Others are
kept in the models folder as m1, m2 and so on. The network never changes while you listen, and its
own copy is never taken for the truth.

You do not need to train. The network supplied is ready to use. If you want to, stop the decoder
first, then:

    python morse_ai.py master --from m14 --hours 9

Use the name of your best network from python morse_ai.py models air.

- Ctrl+C stops it and keeps the progress. Run the same command, with the same --from name, to carry
  on.
- Every 20 minutes it sits an exam. A clearly better network is saved under a new number, but not
  put in use.
- Watch the REAL CONTESTS lines at the bottom of the exam. They use recordings from the air.
  Everything above is simulated.
- Stop when REAL CONTESTS "all" has not risen by at least 0.3 points in 3 hours. Smaller changes are
  mostly luck.
- If it says graphics memory full: now working in 4 pieces, it is safe but slower. Stop, close
  browsers, video and games, and start again.
- Training and decoding compete for the graphics card. Stop training before a contest.

What it practises on: half contest-like signals, with strong and weak stations taking turns on one
pitch, close neighbours and quick fading; the rest mostly single stations in all kinds of trouble,
with some empty noise. Static recorded by your own radio is mixed in if you have used --collect.
Real clips are used only when somebody other than the program says what was sent.


11. CALLSIGN LISTS AND YOUR OWN SETTINGS
========================================

Lists are optional. A call that is not listed loses nothing, but a list helps with weak ones. Make a
folder named callsigns beside morse_ai.py and copy in any of these:

- MASTER.SCP, the Super Check Partial list. The program finds N1MM's copy by itself if N1MM is on
  the same PC. .db and .dta files work too.
- patt3ch.lst, the Reverse Beacon Network's callsign patterns. CW Skimmer Server keeps it in its
  Reference folder.
- watch.lst, your own list, one call to a line.

--config FILE reads your own thresholds from a JSON file. Give only what you want to change; the
names are at the top of callsigns.py:

    {"levels": {"balanced": {"confirm": 0.97, "repeats": {"unknown": 4}}}, "weights": {"after_de": 3.5}, "minutes": 20}


12. LETTING IT TUNE THE RADIO
=============================

This uses Hamlib (https://hamlib.github.io), which supports many radios. Close N1MM first, because
both need the radio's COM port. Find your radio's number with rigctl -l, then leave this running in
another window, with your own number, port and speed:

    rigctld -m NUMBER -r COM5 -s 38400

Then:

    python morse_ai.py listen --device 4 --collect --rig localhost:4532 --scan auto

It skips empty frequencies in a few seconds, stays up to 3 minutes on readable Morse, and returns
more often to good places.

  --scan        What it covers
  -----------   ------------------------------------------------------------------------------
  auto          20, 17, 15, 12, 10, 30, 40 m from 7 am to 6 pm; 40, 80, 30, 160, 20 m at night
  all           Every CW band, 160 to 6 m
  40m,20m       The CW part of the bands you name
  calling       QRP, slow-speed and club calling frequencies
  w1aw          ARRL code practice and bulletins
  beacons       NCDXF/IARU beacons
  7.025-7.040   Your own range in MHz

Mix them with commas. For a filter other than 500 Hz use, for example, --filter 1000 --scan-step
700.

It sends only frequency and CW-mode commands. Still, turn VOX and break-in off, or the power to
minimum, when leaving a radio unattended.


13. FILES AND FOLDERS
=====================

  Name                             What it is                        Safe to delete?
  ------------------------------   -------------------------------   -------------------------------
  morse_ai.py and the other .py    The program                       No
  files
  morse_model.pt                   The network in use                No
  words.txt                        English words and how common      No
                                   they are, for likely words
  models                           Saved networks and their          Not if you want to go back
                                   record, models.json
  archive                          Recordings of the original        Yes, but they are useful
                                   audio
  heard                            Short practice clips, .npz.       Yes
                                   Kept to about 250 MB
  callsigns                        Your callsign lists               Your choice
  air_exam.npz                     Real contest recordings used as   Only if you never train or use
                                   a test                            models air
  master_progress_....pt           Unfinished training               Yes, but training starts over
  contest_log.csv, .adi            Its own log, when used without    Your choice
                                   N1MM
  errors.txt                       Faults it stepped over. Please    Yes
                                   send it along
  previous_version                 The program files from the        Yes
                                   version before
  README.txt, CHANGELOG.txt,       This guide, what changed in       Yes, but keep the license with
  LICENSE.txt                      each version, and the license     any copy you share
  STATUS.md                        Development notes and test        Yes
                                   results
  example.wav                      A test recording                  Yes

The archive folder stays under 40 GB by itself. At the limit it removes files evenly by kind: half
the space is for weak and doubtful signals. To keep one for good, put "keep": true in its .json. It
also stops recording when less than 5 GB of disk is free.


14. WHEN SOMETHING GOES WRONG
=============================

  What you see                                      What to do
  -----------------------------------------------   ------------------------------------------------
  No sound is arriving                              Run levels. Check the cable, the radio's USB
                                                    output level, and Windows' privacy setting that
                                                    lets apps use the microphone
  Invalid number of channels, or the input will     Use another number for the same input from
  not open                                          devices; the MME one is the safest
  Too loud, or clipping                             Lower the radio's USB output or the Windows
                                                    input level
  Sound but no text                                 Check that the pitch is between 300 and 1200 Hz,
                                                    noise reduction is off, and the mode is CW
  gpu says CPU                                      Update the graphics driver and repeat the
                                                    PyTorch line in section 2
  No frequency from N1MM                            Run n1mm. On two PCs, N1MM needs the decoder
                                                    PC's address. Check the firewall
  MASTER.SCP not found                              Only a warning. Give the full path with --calls,
                                                    or put it in the callsigns folder
  invalid choice                                    The old version is still in place. Check with
                                                    python morse_ai.py --version
  The page is gone                                  Open http://127.0.0.1:8073/ again
  [a fault was noted in errors.txt ...]             Decoding goes on. Send errors.txt with your
                                                    recordings

Dante Via sends sound to each application separately and only lists applications that are recording.
Start listen with the Dante Via Receive input, leave it running, then drag the radio onto Python in
Dante Via.

A completely clean start, to test the installation: unzip into a new folder such as C:\morse_test
and work there. The two folders do not affect each other.


15. HOW GOOD IS IT?
===================

On 521 pieces of two real contests, received on one station's FTDX10, the network supplied since
version 0.20 (m19, 31 December 2026) read:

                            Letters right
  -----------------------   -------------
  All                       97.3%
  Clear signals             98.7%
  Weak or crowded signals   89.4%

91% of the pieces had no mistake. The practice signals were designed after studying those same
recordings, so expect somewhat less on a new contest or another radio.

- It copied a W1AW bulletin, with slow fading, at 96.2% of letters right. Likely words raised whole
  words right from 316 to 337 of 384.
- Hand-sent contacts are harder, because the spacing is loose. That has not been measured yet.
- On ten minutes of simulated noise it printed no false letters.
- The weakest areas are signals deep in the noise, heavy static crashes, and two stations very close
  in pitch.
- It has not been compared with a skilled operator copying the same recordings. eartest lets you try
  it against your own ears.
- It handles about 9 to 42 WPM best, and the characters A to Z, 0 to 9 and / ? . , =

Always check an unusual call or number before you log it.


16. LICENSE
===========

Copyright (c) 2026 Robert Nemitz, K9SAT. Morse AI, including the network supplied with it, is free
and open source under the MIT License. You may use it, change it and share it, as long as you keep
the copyright and license notice with it. It comes with no warranty. The full text is in LICENSE.txt
(LICENSE on GitHub).

words.txt is adapted from [wordfreq](https://github.com/rspeer/wordfreq) by Robyn Speer and is under
its own license, CC BY-SA 4.0.

Python, PyTorch and the other packages it installs have their own licenses, and so do callsign lists
such as MASTER.SCP, which are not included.
