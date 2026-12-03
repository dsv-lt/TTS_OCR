package com.dsvlt.ttsocroverlay

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import java.net.HttpURLConnection
import java.net.URL

object TermuxLauncher {
    const val TERMUX_PACKAGE = "com.termux"
    const val RUN_COMMAND_PERMISSION = "com.termux.permission.RUN_COMMAND"
    private const val ACTION_RUN_COMMAND = "com.termux.RUN_COMMAND"
    private const val SERVICE_RUN_COMMAND = "com.termux.app.RunCommandService"
    private const val BASH_BIN_PATH = "/data/data/com.termux/files/usr/bin/bash"
    private const val START_SCRIPT_PATH = "/data/data/com.termux/files/home/TTS_OCR/tablet/start_termux.sh"

    fun isTermuxInstalled(context: Context): Boolean {
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                context.packageManager.getPackageInfo(
                    TERMUX_PACKAGE,
                    PackageManager.PackageInfoFlags.of(0)
                )
            } else {
                @Suppress("DEPRECATION")
                context.packageManager.getPackageInfo(TERMUX_PACKAGE, 0)
            }
            true
        } catch (_: Exception) {
            false
        }
    }

    fun hasRunCommandPermission(context: Context): Boolean {
        return context.checkSelfPermission(RUN_COMMAND_PERMISSION) == PackageManager.PERMISSION_GRANTED
    }

    fun isServerHealthy(baseUrl: String, apiToken: String = ""): Boolean {
        var conn: HttpURLConnection? = null
        return try {
            val url = URL("${baseUrl.trimEnd('/')}/health")
            conn = (url.openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 1500
                readTimeout = 1500
                if (apiToken.isNotEmpty()) {
                    setRequestProperty("X-API-Token", apiToken)
                }
            }
            conn.responseCode in 200..299
        } catch (_: Exception) {
            false
        } finally {
            conn?.disconnect()
        }
    }

    fun startTermuxServer(context: Context, prefs: Prefs): Result<Unit> {
        if (!isTermuxInstalled(context)) {
            return Result.failure(IllegalStateException("Termux не установлен."))
        }
        if (!hasRunCommandPermission(context)) {
            return Result.failure(SecurityException("Нет разрешения com.termux.permission.RUN_COMMAND."))
        }

        val args = mutableListOf(
            START_SCRIPT_PATH,
            prefs.defaultSpeaker,
            "--male-speaker",
            prefs.maleSpeaker,
            "--female-speaker",
            prefs.femaleSpeaker
        )
        if (prefs.apiToken.isNotEmpty()) {
            args.add("--api-token")
            args.add(prefs.apiToken)
        }

        val intent = Intent(ACTION_RUN_COMMAND).apply {
            setClassName(TERMUX_PACKAGE, SERVICE_RUN_COMMAND)
            putExtra("com.termux.RUN_COMMAND_PATH", BASH_BIN_PATH)
            putExtra("com.termux.RUN_COMMAND_ARGUMENTS", args.toTypedArray())
            putExtra("com.termux.RUN_COMMAND_WORKDIR", "/data/data/com.termux/files/home/TTS_OCR")
            putExtra("com.termux.RUN_COMMAND_BACKGROUND", true)
        }
        return try {
            context.startForegroundService(intent)
            Result.success(Unit)
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    fun ensureServerReady(
        context: Context,
        prefs: Prefs,
        maxWaitMs: Long = 55000L,
        isCancelled: () -> Boolean = { false }
    ): Result<Boolean> {
        if (isServerHealthy(prefs.serverUrl, prefs.apiToken)) {
            return Result.success(true)
        }
        val launchRes = startTermuxServer(context, prefs)
        if (launchRes.isFailure) {
            return Result.failure(launchRes.exceptionOrNull() ?: RuntimeException("Не удалось запустить Termux."))
        }
        val startedAt = System.currentTimeMillis()
        val deadline = startedAt + maxWaitMs
        var retried = false
        while (System.currentTimeMillis() < deadline) {
            if (isCancelled()) {
                return Result.success(false)
            }
            if (isServerHealthy(prefs.serverUrl, prefs.apiToken)) {
                return Result.success(true)
            }
            if (!retried && (System.currentTimeMillis() - startedAt) >= 18000L) {
                retried = true
                startTermuxServer(context, prefs)
            }
            try {
                Thread.sleep(600L)
            } catch (_: InterruptedException) {
                return Result.success(false)
            }
        }
        return Result.failure(
            RuntimeException(
                "Сервер в Termux не ответил за ${maxWaitMs / 1000} с. Проверьте ~/TTS_OCR/server.log в Termux."
            )
        )
    }
}
