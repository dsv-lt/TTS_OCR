package com.dsvlt.ttsocroverlay

import android.content.Context

class Prefs(context: Context) {
    private val sp = context.getSharedPreferences("tts_ocr_prefs", Context.MODE_PRIVATE)

    var serverUrl: String
        get() = sp.getString("server_url", "http://127.0.0.1:5000") ?: "http://127.0.0.1:5000"
        set(value) = sp.edit().putString("server_url", value.trim().trimEnd('/')).apply()

    var maleSpeaker: String
        get() = sp.getString("male_speaker", "eugene") ?: "eugene"
        set(value) = sp.edit().putString("male_speaker", value).apply()

    var femaleSpeaker: String
        get() = sp.getString("female_speaker", "xenia") ?: "xenia"
        set(value) = sp.edit().putString("female_speaker", value).apply()

    var defaultSpeaker: String
        get() = sp.getString("default_speaker", "eugene") ?: "eugene"
        set(value) = sp.edit().putString("default_speaker", value).apply()

    var speed: Float
        get() = sp.getFloat("speed", 1.25f).coerceIn(0.6f, 2.0f)
        set(value) = sp.edit().putFloat("speed", value.coerceIn(0.6f, 2.0f)).apply()

    var playbackMode: String
        get() = sp.getString("playback_mode", "queue") ?: "queue"
        set(value) = sp.edit().putString("playback_mode", value).apply()

    var intervalMs: Long
        get() = sp.getLong("interval_ms", 350L).coerceIn(200L, 3000L)
        set(value) = sp.edit().putLong("interval_ms", value.coerceIn(200L, 3000L)).apply()

    var overlayX: Int
        get() = sp.getInt("overlay_x", 0)
        set(value) = sp.edit().putInt("overlay_x", value).apply()

    var overlayY: Int
        get() = sp.getInt("overlay_y", 280)
        set(value) = sp.edit().putInt("overlay_y", value).apply()
}
