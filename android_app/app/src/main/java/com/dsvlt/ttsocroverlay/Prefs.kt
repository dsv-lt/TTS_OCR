package com.dsvlt.ttsocroverlay

import android.content.Context
import java.net.URI

class Prefs(context: Context) {
    private val sp = context.getSharedPreferences("tts_ocr_prefs", Context.MODE_PRIVATE)

    companion object {
        private const val DEFAULT_SERVER_URL = "http://127.0.0.1:5000"
        private val ALLOWED_HOSTS = setOf("127.0.0.1", "localhost", "::1", "[::1]")

        fun sanitizeLoopbackUrl(raw: String?): String {
            val trimmed = (raw ?: "").trim().trimEnd('/')
            if (trimmed.isEmpty()) return DEFAULT_SERVER_URL
            return try {
                val uri = URI(trimmed)
                val scheme = uri.scheme?.lowercase()
                val host = uri.host?.lowercase()
                if ((scheme == "http" || scheme == "https") && host != null && host in ALLOWED_HOSTS) {
                    trimmed
                } else {
                    DEFAULT_SERVER_URL
                }
            } catch (_: Exception) {
                DEFAULT_SERVER_URL
            }
        }
    }

    var serverUrl: String
        get() = sanitizeLoopbackUrl(sp.getString("server_url", DEFAULT_SERVER_URL))
        set(value) = sp.edit().putString("server_url", sanitizeLoopbackUrl(value)).apply()

    var apiToken: String
        get() = (sp.getString("api_token", "") ?: "").trim()
        set(value) = sp.edit().putString("api_token", value.trim()).apply()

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
