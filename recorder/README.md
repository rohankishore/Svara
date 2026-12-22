# Svara Recorder
This's the source code for the PWA app for volunteers to record their voices to contribute to the project. 

## The basic idea
We show lines of text, which the users will read out. We then manually check if the user did actually read the actual text or not. If yes, then we use the voice for training.

## Data Collected
We collect the voice recordings, their accent nativity (suppose if he/she is from Trivandrum or Thrissur), and the text that they read (which is pre-fed).

## How does it work?
1. Open the link and optionally "Add to Home Screen".
2. Consent: choose "train only" or "train and publish".
3. Profile: pick an accent; the app assigns an ID like thrissur_f02.
4. Mic check: record a few seconds of silence and a test line.
5. Record: a line appears, they tap record, speak, stop, listen, then redo or accept.
6. Save: the clip goes into IndexedDB (storage inside the browser).
7. Upload: when online, it goes to your backend, and the local copy is deleted only after the upload is confirmed.

So, basically:
```
Mic → AudioWorklet → WAV → IndexedDB → upload 
→ private storage → We review → dataset

```