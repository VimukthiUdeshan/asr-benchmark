# Recording your own test set (15-20 clips)

**Plan the grid first** (aim for ~15-20 clips, 15-30 s each, ~6-8 min total):
- 3+ speakers (you + 2 friends/family; vary accent and gender if you can)
- 2 devices: phone voice recorder and laptop mic
- 2 environments: quiet room, and noisy (fan, street window, TV in background, cafe)
- Every speaker/device/environment combo you can manage, 1-3 clips each

**Read a script, don't improvise.** Write the sentences first; the script IS the reference.
Then fix the reference to match what was actually said (people skip/add words).
Mix content: plain sentences, numbers/dates/times ("3:45 pm", "March 12th", "1,250 rupees"),
a few names and technical terms, one clip with a long pause in the middle, one with a false start.

**Technical:** wav/m4a/mp3 are all fine (any sample rate: the pipeline converts to 16 kHz mono).
Don't use phone "enhance" filters if you want a raw test. Keep 20-30 cm from the mic.
Name files clip01.wav ... and put them in data/own/audio/.

**References:** copy references_template.csv to references.csv. Write what was SAID, words only,
normal spelling; punctuation/case don't matter (they are normalised away). Keep numbers however you
like ("20" or "twenty"), the English normaliser treats them the same. Don't copy Whisper's output
and "fix" it: that biases the test in Whisper's favour. Transcribe by ear first.

**Privacy:** audio is gitignored by default. Only commit recordings of people who agreed.
