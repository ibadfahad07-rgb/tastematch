# TasteMatch

A private website on your laptop. It learns the sound of your Spotify liked songs and tells you whether a recommended song is worth your time.

## Starting it

Double-click **`start.command`**. Your browser opens at http://127.0.0.1:8765.
(If macOS blocks it the first time: right-click the file, choose **Open**, then **Open** again.)

To stop it, close the Terminal window.

## Step 1: Import your liked songs (one time)

1. Go to **https://exportify.app** and click **Get Started**. Log in with Spotify. It only reads your library.
2. Next to **Liked Songs**, click **Export**. A `.csv` file downloads.
3. In TasteMatch, open the **Import** tab and drop that file in.

The import then runs by itself, at roughly 1–2 seconds per song. 1,000 songs takes about 20–30 minutes.
Got new likes later? Export again and drop the new file in. Songs already analysed are skipped.

## Step 2: Check a song

Paste a Spotify link in **Check a song** (in Spotify: ⋯ → Share → Copy song link).
You can also type `artist - song`, but a Spotify link gives more data.

You get:
- **Match %**: how close the song is to your taste, compared with your own liked songs.
  50% means "as typical of you as your average liked song".
  **35%+ = Listen**, **12–35% = Maybe**, **under 12% = Skip**.
- Every measurement shown against your normal range (the green band holds 80% of your songs).
- The 5 songs you already like that are most similar.
- A 30-second preview to play.

## Where the sound data comes from

| Measurement | Source |
|---|---|
| Energy, danceability, mood, tempo, loudness, acoustic, instrumental, speechiness, live feel | **ReccoBeats** (free; same kind of data Spotify used to provide) |
| Bass, sub-bass, mid-bass, bass punch, brightness, treble, dynamics, busyness | Measured **on your laptop** from Deezer's free 30-second preview |

## The maths

1. Each song becomes a list of 17 numbers.
2. For each number, your profile stores the **mean** and **standard deviation** of all your liked songs.
3. A new song's numbers become **z-scores**: how many standard deviations each one is from your average.
   Within ±1 = "in your zone", ±1–2 = "a bit off", beyond ±2 = "way off".
4. The song is compared with **your 10 most similar liked songs**, not just your average. That way, if you like both chill and hard songs, a chill recommendation is judged against your chill songs.
5. The distance is ranked against your own library to give the match %.

6. The song also gets a **genre & artist** score: do you like this artist, similar artists, or this genre? (Deezer data.)
   The two are multiplied, so a song must fit on both, and the result is ranked against your own songs.
   Change the balance with the slider at the top of **My taste**.

In **My taste** you can set how much each measurement matters (0 = ignore, 3 = very important). Bass is set to count double by default.

## Your data

Everything is stored in the `data/` folder on your laptop. Nothing is uploaded except the song IDs and names needed to look up each song.

## Requirements

macOS or Linux with [uv](https://docs.astral.sh/uv/) installed. `start.command` (or `uv run python app.py`) installs everything else on first start.

## License

MIT, see [LICENSE](LICENSE).
