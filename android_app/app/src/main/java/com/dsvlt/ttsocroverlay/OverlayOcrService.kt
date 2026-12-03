package com.dsvlt.ttsocroverlay

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.AudioAttributes
import android.media.ImageReader
import android.media.MediaPlayer
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.util.DisplayMetrics
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.WindowManager
import android.widget.TextView
import android.widget.Toast
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.nio.ByteBuffer
import java.util.ArrayDeque
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt
import org.json.JSONObject

class OverlayOcrService : Service() {

    companion object {
        const val ACTION_START = "com.dsvlt.ttsocroverlay.START"
        const val ACTION_STOP = "com.dsvlt.ttsocroverlay.STOP"
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_DATA = "result_data"

        private const val CHANNEL_ID = "tts_ocr_overlay_channel"
        private const val NOTIF_ID = 1042

        private const val STATE_PAUSED = 0
        private const val STATE_STARTING = 1
        private const val STATE_ACTIVE = 2

        private const val DIFF_W = 80
        private const val DIFF_H = 45
        private const val PIXEL_DIFF_THRESHOLD = 0.004f
    }

    private data class SentenceJob(
        val text: String,
        val speaker: String,
        val speed: Float,
        val generation: Int,
        val utteranceId: Long
    )

    private data class OcrRecognizeResult(
        val text: String,
        val speaker: String,
        val character: String,
        val sentences: List<String>
    )

    private lateinit var prefs: Prefs
    private lateinit var windowManager: WindowManager
    private val mainHandler = Handler(Looper.getMainLooper())

    private var overlayButton: TextView? = null
    private var buttonBg: GradientDrawable? = null
    private var buttonParams: WindowManager.LayoutParams? = null

    private val captureLock = Any()
    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var captureWidth = 0
    private var captureHeight = 0
    private var prevFrameLuma: ByteArray? = null
    private val scaledPixels = IntArray(DIFF_W * DIFF_H)
    private var rowPackBuffer: ByteBuffer? = null

    private val currentState = AtomicInteger(STATE_PAUSED)
    private val destroyed = AtomicBoolean(false)
    private val needResetOcr = AtomicBoolean(true)
    private val foregroundStarted = AtomicBoolean(false)
    private val utteranceCounter = AtomicLong(0L)

    private var captureThread: Thread? = null
    private var synthThread: Thread? = null
    private var audioThread: Thread? = null
    private val ttsLock = Object()
    private val ttsQueue = ArrayDeque<SentenceJob>()
    private val audioLock = Object()
    private val wavQueue = ArrayDeque<File>()
    private var mediaPlayer: MediaPlayer? = null
    private var playbackGeneration = 0

    private val projectionCallback = object : MediaProjection.Callback() {
        override fun onStop() {
            mainHandler.post { stopSelf() }
        }
    }

    override fun onCreate() {
        super.onCreate()
        CrashLog.install(applicationContext)
        prefs = Prefs(this)
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        try {
            cacheDir.listFiles { f -> f.name.startsWith("ocr_tts_") && f.name.endsWith(".wav") }?.forEach {
                it.delete()
            }
        } catch (_: Throwable) {
        }
        createNotificationChannel()
        startSynthThread()
        startAudioThread()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }

        val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED)
            ?: Activity.RESULT_CANCELED
        val data: Intent? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent?.getParcelableExtra(EXTRA_DATA, Intent::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent?.getParcelableExtra(EXTRA_DATA)
        }

        if (resultCode != Activity.RESULT_OK || data == null) {
            showToast("Не получено разрешение на захват экрана.")
            stopSelf()
            return START_NOT_STICKY
        }

        try {
            if (!foregroundStarted.getAndSet(true)) {
                startForegroundCompat()
            }
            if (overlayButton == null) {
                createOverlayButton()
            }
            val mgr = getSystemService(MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            val proj = mgr.getMediaProjection(resultCode, data)
            if (proj == null) {
                showToast("Не удалось инициализировать MediaProjection.")
                stopSelf()
                return START_NOT_STICKY
            }
            proj.registerCallback(projectionCallback, mainHandler)
            val prevProj: MediaProjection?
            synchronized(captureLock) {
                prevProj = mediaProjection
                if (prevProj != null) {
                    releaseVirtualDisplayLocked()
                }
                mediaProjection = proj
            }
            if (prevProj != null) {
                try {
                    prevProj.unregisterCallback(projectionCallback)
                } catch (_: Throwable) {
                }
                try {
                    prevProj.stop()
                } catch (_: Throwable) {
                }
            }
        } catch (t: Throwable) {
            CrashLog.recordError(applicationContext, "onStartCommand", t)
            showToast("Ошибка запуска оверлея: ${t.javaClass.simpleName}: ${t.message}")
            stopSelf()
            return START_NOT_STICKY
        }
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        destroyed.set(true)
        pauseOcrAndAudio()
        synchronized(ttsLock) {
            (ttsLock as java.lang.Object).notifyAll()
        }
        synchronized(audioLock) {
            (audioLock as java.lang.Object).notifyAll()
        }
        synthThread?.interrupt()
        audioThread?.interrupt()
        captureThread?.interrupt()

        val projToStop: MediaProjection?
        synchronized(captureLock) {
            releaseVirtualDisplayLocked()
            projToStop = mediaProjection
            mediaProjection = null
        }
        try {
            projToStop?.unregisterCallback(projectionCallback)
        } catch (_: Throwable) {
        }
        try {
            projToStop?.stop()
        } catch (_: Throwable) {
        }

        overlayButton?.let { btn ->
            try {
                windowManager.removeView(btn)
            } catch (_: Throwable) {
            }
        }
        overlayButton = null
        super.onDestroy()
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val nm = getSystemService(NotificationManager::class.java)
            val ch = NotificationChannel(
                CHANNEL_ID,
                "Arknights OCR TTS",
                NotificationManager.IMPORTANCE_LOW
            )
            nm.createNotificationChannel(ch)
        }
    }

    private fun startForegroundCompat() {
        val notif = buildNotification("Боковая кнопка активна")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
        } else {
            startForeground(NOTIF_ID, notif)
        }
    }

    private fun buildNotification(text: String): Notification {
        val openIntent = Intent(this, MainActivity::class.java)
        val pi = PendingIntent.getActivity(
            this,
            0,
            openIntent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return Notification.Builder(this, CHANNEL_ID)
            .setContentTitle("Arknights TTS OCR")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentIntent(pi)
            .setOngoing(true)
            .build()
    }

    private fun updateNotificationText(text: String) {
        try {
            val nm = getSystemService(NotificationManager::class.java)
            nm.notify(NOTIF_ID, buildNotification(text))
        } catch (_: Throwable) {
        }
    }

    private fun dp(value: Int): Int {
        return (value * resources.displayMetrics.density).roundToInt()
    }

    private fun getScreenSizeAndDpi(): Triple<Int, Int, Int> {
        val dpi = max(120, resources.displayMetrics.densityDpi)
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val bounds = windowManager.maximumWindowMetrics.bounds
            Triple(max(1, bounds.width()), max(1, bounds.height()), dpi)
        } else {
            val metrics = DisplayMetrics()
            @Suppress("DEPRECATION")
            windowManager.defaultDisplay.getRealMetrics(metrics)
            Triple(max(1, metrics.widthPixels), max(1, metrics.heightPixels), max(120, metrics.densityDpi))
        }
    }

    private fun createOverlayButton() {
        val sizePx = dp(48)
        val bg = GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(Color.argb(215, 78, 84, 92))
            setStroke(dp(2), Color.argb(230, 235, 240, 245))
        }
        buttonBg = bg

        val btn = TextView(this).apply {
            text = "▶"
            textSize = 18f
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER
            background = bg
            elevation = dp(6).toFloat()
        }

        val params = WindowManager.LayoutParams(
            sizePx,
            sizePx,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = prefs.overlayX
            y = prefs.overlayY
        }

        val touchSlop = ViewConfiguration.get(this).scaledTouchSlop
        var downRawX = 0f
        var downRawY = 0f
        var startX = 0
        var startY = 0
        var moved = false
        var longPressed = false

        val longPressRunnable = Runnable {
            try {
                longPressed = true
                val openApp = Intent(this@OverlayOcrService, MainActivity::class.java).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                startActivity(openApp)
            } catch (t: Throwable) {
                CrashLog.recordError(applicationContext, "longPress", t)
                showToast("Не удалось открыть настройки: ${t.message}")
            }
        }

        btn.setOnTouchListener { _: View, event: MotionEvent ->
            try {
                when (event.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        downRawX = event.rawX
                        downRawY = event.rawY
                        startX = params.x
                        startY = params.y
                        moved = false
                        longPressed = false
                        mainHandler.postDelayed(longPressRunnable, 550L)
                        true
                    }

                    MotionEvent.ACTION_MOVE -> {
                        val dx = (event.rawX - downRawX).roundToInt()
                        val dy = (event.rawY - downRawY).roundToInt()
                        if (abs(dx) > touchSlop || abs(dy) > touchSlop) {
                            moved = true
                            mainHandler.removeCallbacks(longPressRunnable)
                        }
                        if (moved) {
                            val (sw, sh, _) = getScreenSizeAndDpi()
                            params.x = (startX + dx).coerceIn(0, max(0, sw - sizePx))
                            params.y = (startY + dy).coerceIn(0, max(0, sh - sizePx))
                            try {
                                windowManager.updateViewLayout(btn, params)
                            } catch (_: Throwable) {
                            }
                        }
                        true
                    }

                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                        mainHandler.removeCallbacks(longPressRunnable)
                        if (moved) {
                            val (sw, _, _) = getScreenSizeAndDpi()
                            val mid = (sw - sizePx) / 2
                            params.x = if (params.x <= mid) 0 else max(0, sw - sizePx)
                            prefs.overlayX = params.x
                            prefs.overlayY = params.y
                            try {
                                windowManager.updateViewLayout(btn, params)
                            } catch (_: Throwable) {
                            }
                        } else if (!longPressed && event.actionMasked == MotionEvent.ACTION_UP) {
                            onFloatingButtonClicked()
                        }
                        true
                    }

                    else -> false
                }
            } catch (t: Throwable) {
                CrashLog.recordError(applicationContext, "onTouch", t)
                showToast("Ошибка кнопки: ${t.javaClass.simpleName}")
                true
            }
        }

        overlayButton = btn
        buttonParams = params
        windowManager.addView(btn, params)
        updateButtonVisual(STATE_PAUSED)
    }

    private fun updateButtonVisual(state: Int) {
        mainHandler.post {
            val btn = overlayButton ?: return@post
            val bg = buttonBg ?: return@post
            when (state) {
                STATE_PAUSED -> {
                    bg.setColor(Color.argb(215, 78, 84, 92))
                    btn.text = "▶"
                }

                STATE_STARTING -> {
                    bg.setColor(Color.argb(230, 217, 145, 22))
                    btn.text = "…"
                }

                STATE_ACTIVE -> {
                    bg.setColor(Color.argb(230, 38, 166, 91))
                    btn.text = "❚❚"
                }
            }
        }
    }

    private fun onFloatingButtonClicked() {
        if (currentState.get() == STATE_PAUSED) {
            startOcrSession()
        } else {
            pauseOcrAndAudio()
        }
    }

    private fun pauseOcrAndAudio() {
        currentState.set(STATE_PAUSED)
        prevFrameLuma = null
        updateButtonVisual(STATE_PAUSED)
        updateNotificationText("Боковая кнопка на паузе")
        captureThread?.interrupt()
        captureThread = null
        clearAudioQueueAndStopPlayer()
    }

    private fun startOcrSession() {
        if (!currentState.compareAndSet(STATE_PAUSED, STATE_STARTING)) {
            return
        }
        prevFrameLuma = null
        updateButtonVisual(STATE_STARTING)
        updateNotificationText("Запуск сервера Termux...")
        needResetOcr.set(true)

        val worker = Thread {
            try {
                val ready = TermuxLauncher.ensureServerReady(
                    context = this,
                    prefs = prefs,
                    maxWaitMs = 55000L,
                    isCancelled = { destroyed.get() || currentState.get() == STATE_PAUSED }
                )
                if (destroyed.get() || currentState.get() == STATE_PAUSED) {
                    return@Thread
                }
                if (ready.isFailure || ready.getOrNull() != true) {
                    val err = ready.exceptionOrNull()
                    if (err != null) {
                        CrashLog.recordError(applicationContext, "ensureServerReady", err)
                    }
                    val msg = err?.message ?: "Сервер Termux недоступен"
                    showToast(msg)
                    currentState.set(STATE_PAUSED)
                    updateButtonVisual(STATE_PAUSED)
                    updateNotificationText("Сервер не ответил")
                    return@Thread
                }

                currentState.set(STATE_ACTIVE)
                updateButtonVisual(STATE_ACTIVE)
                updateNotificationText("OCR активен")
                runCaptureLoop()
            } catch (t: Throwable) {
                CrashLog.recordError(applicationContext, "startOcrSession", t)
                showToast("Ошибка запуска OCR: ${t.javaClass.simpleName}: ${t.message}")
                currentState.set(STATE_PAUSED)
                updateButtonVisual(STATE_PAUSED)
                updateNotificationText("Ошибка OCR")
            }
        }
        captureThread = worker
        worker.start()
    }

    private fun runOnMainSync(block: () -> Unit): Boolean {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            block()
            return true
        }
        val latch = CountDownLatch(1)
        var capturedError: Throwable? = null
        mainHandler.post {
            try {
                block()
            } catch (t: Throwable) {
                capturedError = t
            } finally {
                latch.countDown()
            }
        }
        val completed = latch.await(4, TimeUnit.SECONDS)
        capturedError?.let { throw it }
        return completed
    }

    private fun ensureVirtualDisplayMatchesScreen(): Boolean {
        if (destroyed.get()) return false
        val (rawW, rawH, dpi) = getScreenSizeAndDpi()
        val maxSide = max(rawW, rawH)
        val scale = if (maxSide > 960) 960f / maxSide.toFloat() else 1f
        val targetW = max(64, (rawW * scale).roundToInt())
        val targetH = max(64, (rawH * scale).roundToInt())

        val proj: MediaProjection
        val existingVd: VirtualDisplay?
        val oldReader: ImageReader?
        synchronized(captureLock) {
            proj = mediaProjection ?: return false
            existingVd = virtualDisplay
            oldReader = imageReader
            if (existingVd != null && oldReader != null && targetW == captureWidth && targetH == captureHeight) {
                return true
            }
        }

        // Вызов главного потока строго ВНЕ captureLock во избежание AB-BA deadlock с onDestroy().
        var newReader: ImageReader? = null
        var newVd: VirtualDisplay? = null
        val completed = runOnMainSync {
            if (destroyed.get()) return@runOnMainSync
            val reader = ImageReader.newInstance(targetW, targetH, PixelFormat.RGBA_8888, 2)
            if (existingVd == null) {
                newVd = proj.createVirtualDisplay(
                    "tts_ocr_capture",
                    targetW,
                    targetH,
                    dpi,
                    DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                    reader.surface,
                    null,
                    mainHandler
                )
            } else {
                existingVd.resize(targetW, targetH, dpi)
                existingVd.setSurface(reader.surface)
                newVd = existingVd
            }
            newReader = reader
        }
        if (!completed || newReader == null || newVd == null) {
            try {
                newReader?.close()
            } catch (_: Throwable) {
            }
            if (existingVd == null) {
                try {
                    newVd?.release()
                } catch (_: Throwable) {
                }
            }
            return false
        }

        synchronized(captureLock) {
            if (destroyed.get() || mediaProjection !== proj) {
                try {
                    newReader?.close()
                } catch (_: Throwable) {
                }
                if (existingVd == null) {
                    try {
                        newVd?.release()
                    } catch (_: Throwable) {
                    }
                }
                return false
            }
            if (existingVd != null && oldReader !== newReader) {
                try {
                    oldReader?.close()
                } catch (_: Throwable) {
                }
            }
            virtualDisplay = newVd
            imageReader = newReader
            captureWidth = targetW
            captureHeight = targetH
            return true
        }
    }

    private fun releaseVirtualDisplayLocked() {
        try {
            virtualDisplay?.release()
        } catch (_: Throwable) {
        }
        virtualDisplay = null
        try {
            imageReader?.close()
        } catch (_: Throwable) {
        }
        imageReader = null
        captureWidth = 0
        captureHeight = 0
    }

    private class FallbackToOcrTtsException : Exception()

    private fun hasScreenChanged(bmp: Bitmap, skipIfStatic: Boolean): Boolean {
        val cropY = (bmp.height * 0.05f).toInt().coerceIn(0, bmp.height - 1)
        val cropped = Bitmap.createBitmap(bmp, 0, cropY, bmp.width, max(1, bmp.height - cropY))
        val small = Bitmap.createScaledBitmap(cropped, DIFF_W, DIFF_H, true)
        if (cropped !== bmp) cropped.recycle()
        small.getPixels(scaledPixels, 0, DIFF_W, 0, 0, DIFF_W, DIFF_H)
        if (small !== bmp) small.recycle()

        val currLuma = ByteArray(DIFF_W * DIFF_H)
        val prev = prevFrameLuma
        var totalDiff = 0L
        var maxBandDiff = 0L
        for (row in 0 until DIFF_H) {
            var rowDiff = 0L
            val rowOffset = row * DIFF_W
            for (col in 0 until DIFF_W) {
                val idx = rowOffset + col
                val px = scaledPixels[idx]
                val luma = ((px shr 16 and 0xff) * 30 + (px shr 8 and 0xff) * 59 + (px and 0xff) * 11) / 100
                currLuma[idx] = luma.toByte()
                if (prev != null) {
                    rowDiff += abs(luma - (prev[idx].toInt() and 0xff))
                }
            }
            totalDiff += rowDiff
            if (rowDiff > maxBandDiff) {
                maxBandDiff = rowDiff
            }
        }
        if (skipIfStatic && prev != null) {
            val globalScore = totalDiff.toFloat() / (DIFF_W * DIFF_H * 255f)
            val bandScore = maxBandDiff.toFloat() / (DIFF_W * 255f)
            if (globalScore < PIXEL_DIFF_THRESHOLD && bandScore < 0.012f) {
                return false
            }
        }
        prevFrameLuma = currLuma
        return true
    }

    private fun grabScreenJpeg(skipIfStatic: Boolean): ByteArray? {
        if (!ensureVirtualDisplayMatchesScreen()) {
            return null
        }
        synchronized(captureLock) {
            val reader = imageReader ?: return null
            val width = captureWidth
            val height = captureHeight
            if (width <= 0 || height <= 0) {
                return null
            }
            val image = reader.acquireLatestImage() ?: return null
            var bitmap: Bitmap? = null
            return try {
                val plane = image.planes[0]
                val buffer = plane.buffer
                val pixelStride = max(1, plane.pixelStride)
                val rowStride = plane.rowStride
                val rowBytes = width * pixelStride
                val rowPadding = rowStride - rowBytes

                val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
                bitmap = bmp
                if (rowPadding <= 0) {
                    bmp.copyPixelsFromBuffer(buffer)
                } else {
                    val rowBuf = ByteArray(rowBytes)
                    val needed = height * rowBytes
                    val existingPack = rowPackBuffer
                    val packed: ByteBuffer = if (existingPack == null || existingPack.capacity() < needed) {
                        ByteBuffer.allocate(needed).also { rowPackBuffer = it }
                    } else {
                        existingPack
                    }
                    packed.clear()
                    for (row in 0 until height) {
                        buffer.position(row * rowStride)
                        buffer.get(rowBuf, 0, rowBytes)
                        packed.put(rowBuf)
                    }
                    packed.flip()
                    bmp.copyPixelsFromBuffer(packed)
                }
                if (!hasScreenChanged(bmp, skipIfStatic)) {
                    return null
                }
                val out = ByteArrayOutputStream()
                bmp.compress(Bitmap.CompressFormat.JPEG, 82, out)
                out.toByteArray()
            } finally {
                bitmap?.recycle()
                image.close()
            }
        }
    }

    private fun runCaptureLoop() {
        try {
            Thread.sleep(150L)
        } catch (_: InterruptedException) {
            return
        }

        while (!destroyed.get() && currentState.get() == STATE_ACTIVE) {
            val tickStart = System.currentTimeMillis()
            try {
                val resetPending = needResetOcr.get()
                val jpeg = grabScreenJpeg(skipIfStatic = !resetPending)
                if (jpeg != null) {
                    val resetFlag = needResetOcr.getAndSet(false)
                    try {
                        val recognized = postOcrRecognize(jpeg, resetFlag)
                        if (recognized != null && currentState.get() == STATE_ACTIVE) {
                            val label = if (recognized.character.isNotEmpty()) {
                                "${recognized.character} [${recognized.speaker}]"
                            } else {
                                "[${recognized.speaker}]"
                            }
                            updateNotificationText("$label: ${recognized.text.take(60)}")
                            enqueueSentences(recognized.sentences, recognized.speaker, prefs.speed)
                        }
                    } catch (_: FallbackToOcrTtsException) {
                        val wavBytes = postOcrFrame(jpeg, resetFlag)
                        if (wavBytes != null && currentState.get() == STATE_ACTIVE) {
                            enqueueWavBytes(wavBytes)
                        }
                    }
                }
            } catch (_: InterruptedException) {
                break
            } catch (t: Throwable) {
                CrashLog.recordError(applicationContext, "captureLoop", t)
                if (currentState.get() == STATE_ACTIVE) {
                    showToast("Ошибка OCR/TTS: ${t.javaClass.simpleName}: ${t.message}")
                    if (t is SecurityException || t is IllegalStateException) {
                        currentState.set(STATE_PAUSED)
                        updateButtonVisual(STATE_PAUSED)
                        break
                    }
                    try {
                        Thread.sleep(1000L)
                    } catch (_: InterruptedException) {
                        break
                    }
                }
            }

            val elapsed = System.currentTimeMillis() - tickStart
            val sleepMs = max(60L, prefs.intervalMs - elapsed)
            try {
                Thread.sleep(sleepMs)
            } catch (_: InterruptedException) {
                break
            }
        }
    }

    private fun postOcrRecognize(jpegBytes: ByteArray, reset: Boolean): OcrRecognizeResult? {
        val base = prefs.serverUrl.trimEnd('/')
        val qMale = URLEncoder.encode(prefs.maleSpeaker, "UTF-8")
        val qFemale = URLEncoder.encode(prefs.femaleSpeaker, "UTF-8")
        val qSpeaker = URLEncoder.encode(prefs.defaultSpeaker, "UTF-8")
        val qReset = if (reset) "1" else "0"
        val endpoint =
            "$base/ocr?speaker=$qSpeaker&male_speaker=$qMale&female_speaker=$qFemale&reset=$qReset"

        val conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = 5000
            readTimeout = 20000
            setRequestProperty("Content-Type", "image/jpeg")
            setRequestProperty("Accept", "application/json")
            if (prefs.apiToken.isNotEmpty()) {
                setRequestProperty("X-API-Token", prefs.apiToken)
            }
            setFixedLengthStreamingMode(jpegBytes.size)
        }
        return try {
            conn.outputStream.use { it.write(jpegBytes) }
            val code = conn.responseCode
            if (code == 204) {
                null
            } else if (code == 404) {
                throw FallbackToOcrTtsException()
            } else if (code in 200..299) {
                val body = conn.inputStream.use { it.readBytes().toString(Charsets.UTF_8) }
                val json = JSONObject(body)
                val text = json.optString("text", "")
                val speaker = json.optString("speaker", prefs.defaultSpeaker)
                val character = json.optString("character", "")
                val arr = json.optJSONArray("sentences")
                val sentences = mutableListOf<String>()
                if (arr != null) {
                    for (i in 0 until arr.length()) {
                        val s = arr.optString(i, "").trim()
                        if (s.isNotEmpty()) {
                            sentences.add(s)
                        }
                    }
                }
                if (sentences.isEmpty() && text.isNotBlank()) {
                    sentences.add(text)
                }
                if (sentences.isEmpty()) {
                    null
                } else {
                    OcrRecognizeResult(
                        text = text,
                        speaker = speaker,
                        character = character,
                        sentences = sentences
                    )
                }
            } else {
                throw RuntimeException("HTTP $code")
            }
        } finally {
            conn.disconnect()
        }
    }

    private fun postTtsWav(text: String, speaker: String, speed: Float): ByteArray {
        val base = prefs.serverUrl.trimEnd('/')
        val payload = JSONObject().apply {
            put("text", text)
            put("speaker", speaker)
            put("speed", speed.toDouble())
            put("auto_speaker", false)
        }.toString().toByteArray(Charsets.UTF_8)

        val conn = (URL("$base/tts").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = 5000
            readTimeout = 20000
            setRequestProperty("Content-Type", "application/json; charset=utf-8")
            setRequestProperty("Accept", "audio/wav")
            if (prefs.apiToken.isNotEmpty()) {
                setRequestProperty("X-API-Token", prefs.apiToken)
            }
            setFixedLengthStreamingMode(payload.size)
        }
        return try {
            conn.outputStream.use { it.write(payload) }
            val code = conn.responseCode
            if (code in 200..299) {
                conn.inputStream.use { it.readBytes() }
            } else {
                throw RuntimeException("TTS HTTP $code")
            }
        } finally {
            conn.disconnect()
        }
    }

    private fun postOcrFrame(jpegBytes: ByteArray, reset: Boolean): ByteArray? {
        val base = prefs.serverUrl.trimEnd('/')
        val qSpeed = URLEncoder.encode(prefs.speed.toString(), "UTF-8")
        val qMale = URLEncoder.encode(prefs.maleSpeaker, "UTF-8")
        val qFemale = URLEncoder.encode(prefs.femaleSpeaker, "UTF-8")
        val qSpeaker = URLEncoder.encode(prefs.defaultSpeaker, "UTF-8")
        val qReset = if (reset) "1" else "0"
        val endpoint =
            "$base/ocr-tts?speed=$qSpeed&speaker=$qSpeaker&male_speaker=$qMale&female_speaker=$qFemale&reset=$qReset"

        val conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = 5000
            readTimeout = 20000
            setRequestProperty("Content-Type", "image/jpeg")
            setRequestProperty("Accept", "audio/wav")
            if (prefs.apiToken.isNotEmpty()) {
                setRequestProperty("X-API-Token", prefs.apiToken)
            }
            setFixedLengthStreamingMode(jpegBytes.size)
        }
        return try {
            conn.outputStream.use { it.write(jpegBytes) }
            val code = conn.responseCode
            if (code == 204) {
                null
            } else if (code in 200..299) {
                conn.inputStream.use { it.readBytes() }
            } else {
                throw RuntimeException("HTTP $code")
            }
        } finally {
            conn.disconnect()
        }
    }

    private fun enqueueSentences(sentences: List<String>, speaker: String, speed: Float) {
        val uid = utteranceCounter.incrementAndGet()
        synchronized(ttsLock) {
            val gen = if (prefs.playbackMode == "interrupt") {
                synchronized(audioLock) {
                    playbackGeneration++
                    while (wavQueue.isNotEmpty()) {
                        wavQueue.removeFirst().delete()
                    }
                    stopCurrentPlayerLocked()
                    playbackGeneration
                }
            } else {
                synchronized(audioLock) { playbackGeneration }
            }

            if (prefs.playbackMode == "interrupt") {
                ttsQueue.clear()
            } else {
                val distinctUids = linkedSetOf<Long>()
                for (job in ttsQueue) {
                    distinctUids.add(job.utteranceId)
                }
                while (distinctUids.size >= 2) {
                    val dropUid = distinctUids.first()
                    distinctUids.remove(dropUid)
                    val iter = ttsQueue.iterator()
                    while (iter.hasNext()) {
                        if (iter.next().utteranceId == dropUid) {
                            iter.remove()
                        }
                    }
                }
            }

            for (s in sentences) {
                val clean = s.trim()
                if (clean.isNotEmpty()) {
                    ttsQueue.addLast(SentenceJob(clean, speaker, speed, gen, uid))
                }
            }
            (ttsLock as java.lang.Object).notifyAll()
        }
    }

    private fun enqueueWavBytes(wavBytes: ByteArray) {
        val file = File.createTempFile("ocr_tts_", ".wav", cacheDir)
        file.writeBytes(wavBytes)

        synchronized(audioLock) {
            if (prefs.playbackMode == "interrupt") {
                playbackGeneration++
                while (wavQueue.isNotEmpty()) {
                    wavQueue.removeFirst().delete()
                }
                stopCurrentPlayerLocked()
            } else {
                while (wavQueue.size >= 6) {
                    wavQueue.removeFirst().delete()
                }
            }
            wavQueue.addLast(file)
            (audioLock as java.lang.Object).notifyAll()
        }
    }

    private fun clearAudioQueueAndStopPlayer() {
        synchronized(ttsLock) {
            ttsQueue.clear()
            synchronized(audioLock) {
                playbackGeneration++
                while (wavQueue.isNotEmpty()) {
                    wavQueue.removeFirst().delete()
                }
                stopCurrentPlayerLocked()
                (audioLock as java.lang.Object).notifyAll()
            }
            (ttsLock as java.lang.Object).notifyAll()
        }
    }

    private fun startSynthThread() {
        val thread = Thread {
            while (!destroyed.get()) {
                val job: SentenceJob
                synchronized(ttsLock) {
                    while (!destroyed.get() && ttsQueue.isEmpty()) {
                        try {
                            (ttsLock as java.lang.Object).wait()
                        } catch (_: InterruptedException) {
                            return@Thread
                        }
                    }
                    if (destroyed.get()) {
                        return@Thread
                    }
                    job = ttsQueue.removeFirst()
                }

                val currentGen = synchronized(audioLock) { playbackGeneration }
                if (currentState.get() != STATE_ACTIVE || job.generation != currentGen) {
                    continue
                }

                var tempFile: File? = null
                try {
                    val wavBytes = postTtsWav(job.text, job.speaker, job.speed)
                    val file = File.createTempFile("ocr_tts_", ".wav", cacheDir)
                    tempFile = file
                    file.writeBytes(wavBytes)

                    synchronized(audioLock) {
                        if (destroyed.get() || currentState.get() != STATE_ACTIVE || job.generation != playbackGeneration) {
                            file.delete()
                        } else {
                            while (wavQueue.size >= 6) {
                                wavQueue.removeFirst().delete()
                            }
                            wavQueue.addLast(file)
                            (audioLock as java.lang.Object).notifyAll()
                        }
                    }
                } catch (_: InterruptedException) {
                    tempFile?.delete()
                    break
                } catch (t: Throwable) {
                    tempFile?.delete()
                    CrashLog.recordError(applicationContext, "synthThread", t)
                }
            }
        }
        synthThread = thread
        thread.start()
    }

    private fun stopCurrentPlayerLocked() {
        val mp = mediaPlayer ?: return
        mediaPlayer = null
        try {
            if (mp.isPlaying) {
                mp.stop()
            }
        } catch (_: Throwable) {
        }
        try {
            mp.release()
        } catch (_: Throwable) {
        }
    }

    private fun startAudioThread() {
        val thread = Thread {
            while (!destroyed.get()) {
                var nextFile: File? = null
                var myGen = 0
                synchronized(audioLock) {
                    while (!destroyed.get() && wavQueue.isEmpty()) {
                        try {
                            (audioLock as java.lang.Object).wait()
                        } catch (_: InterruptedException) {
                            return@Thread
                        }
                    }
                    if (destroyed.get()) {
                        return@Thread
                    }
                    nextFile = wavQueue.removeFirst()
                    myGen = playbackGeneration
                }

                val file = nextFile ?: continue
                var localMp: MediaPlayer? = null
                try {
                    if (currentState.get() != STATE_ACTIVE) {
                        continue
                    }
                    val doneSignal = Object()
                    var finished = false
                    val mp = MediaPlayer()
                    localMp = mp
                    mp.setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                            .build()
                    )
                    mp.setDataSource(file.absolutePath)
                    mp.setOnCompletionListener {
                        synchronized(doneSignal) {
                            finished = true
                            (doneSignal as java.lang.Object).notifyAll()
                        }
                    }
                    mp.setOnErrorListener { _, _, _ ->
                        synchronized(doneSignal) {
                            finished = true
                            (doneSignal as java.lang.Object).notifyAll()
                        }
                        true
                    }
                    mp.prepare()

                    val started = synchronized(audioLock) {
                        if (destroyed.get() || currentState.get() != STATE_ACTIVE || myGen != playbackGeneration) {
                            false
                        } else {
                            mp.start()
                            mediaPlayer = mp
                            localMp = null
                            true
                        }
                    }
                    if (!started) {
                        continue
                    }

                    synchronized(doneSignal) {
                        while (!finished && !destroyed.get() && currentState.get() == STATE_ACTIVE) {
                            synchronized(audioLock) {
                                if (myGen != playbackGeneration) {
                                    finished = true
                                }
                            }
                            if (!finished) {
                                (doneSignal as java.lang.Object).wait(200L)
                            }
                        }
                    }
                } catch (t: Throwable) {
                    CrashLog.recordError(applicationContext, "audioThread", t)
                } finally {
                    try {
                        localMp?.release()
                    } catch (_: Throwable) {
                    }
                    synchronized(audioLock) {
                        stopCurrentPlayerLocked()
                    }
                    file.delete()
                }
            }
        }
        audioThread = thread
        thread.start()
    }

    private fun showToast(text: String) {
        mainHandler.post {
            Toast.makeText(this, text, Toast.LENGTH_SHORT).show()
        }
    }
}
