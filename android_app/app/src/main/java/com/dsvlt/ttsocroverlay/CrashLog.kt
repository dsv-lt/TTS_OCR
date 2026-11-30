package com.dsvlt.ttsocroverlay

import android.content.Context
import android.util.Log
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

object CrashLog {
    private const val FILE_NAME = "last_crash.txt"
    private const val MAX_CHARS = 8000
    @Volatile
    private var installed = false

    fun install(appContext: Context) {
        if (installed) return
        synchronized(this) {
            if (installed) return
            val prevHandler = Thread.getDefaultUncaughtExceptionHandler()
            Thread.setDefaultUncaughtExceptionHandler { thread, throwable ->
                try {
                    recordError(appContext, "Uncaught:${thread.name}", throwable)
                } catch (_: Throwable) {
                }
                prevHandler?.uncaughtException(thread, throwable)
            }
            installed = true
        }
    }

    fun recordError(context: Context, tag: String, throwable: Throwable) {
        try {
            val stamp = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())
            val body = "$stamp [$tag]\n${Log.getStackTraceString(throwable)}"
            val clipped = if (body.length > MAX_CHARS) body.substring(0, MAX_CHARS) else body
            File(context.filesDir, FILE_NAME).writeText(clipped)
        } catch (_: Throwable) {
        }
    }

    fun read(context: Context): String {
        return try {
            val f = File(context.filesDir, FILE_NAME)
            if (f.isFile) f.readText() else ""
        } catch (_: Throwable) {
            ""
        }
    }

    fun clear(context: Context) {
        try {
            File(context.filesDir, FILE_NAME).delete()
        } catch (_: Throwable) {
        }
    }
}
