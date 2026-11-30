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
import java.util.ArrayDeque
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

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
    }

    private lateinit var prefs: Prefs
    private lateinit var windowManager: WindowManager
    private val mainHandler = Handler(Looper.getMainLooper())

    private var overlayButton: TextView? = null
    private var buttonBg: GradientDrawable? = null
    private var buttonParams: WindowManager.LayoutParams? = null

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var captureWidth = 0
    private var captureHeight = 0

    private val currentState = AtomicInteger(STATE_PAUSED)
    private val destroyed = AtomicBoolean(false)
    private val needResetOcr = AtomicBoolean(true)

    private var captureThread: Thread? = null
    private var audioThread: Thread? = null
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
        prefs = Prefs(this)
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        createNotificationChannel()
        startForegroundCompat()
        createOverlayButton()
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

        if (mediaProjection == null) {
            val mgr = getSystemService(MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            val proj = mgr.getMediaProjection(resultCode, data)
            if (proj == null) {
                showToast("Не удалось инициализировать MediaProjection.")
                stopSelf()
                return START_NOT_STICKY
            }
            proj.registerCallback(projectionCallback, mainHandler)
            mediaProjection = proj
        }
        return START_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        destroyed.set(true)
        pauseOcrAndAudio()
        synchronized(audioLock) {
            (audioLock as java.lang.Object).notifyAll()
        }
        audioThread?.interrupt()
        captureThread?.interrupt()

        releaseVirtualDisplay()
        mediaProjection?.unregisterCallback(projectionCallback)
        mediaProjection?.stop()
        mediaProjection = null

        overlayButton?.let { btn ->
            try {
                windowManager.removeView(btn)
            } catch (_: Exception) {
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
        val openIntent = Intent(this, MainActivity::class.java)
        val pi = PendingIntent.getActivity(
            this,
            0,
            openIntent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val notif = Notification.Builder(this, CHANNEL_ID)
            .setContentTitle("Arknights TTS OCR")
            .setContentText("Боковая кнопка активна")
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentIntent(pi)
            .setOngoing(true)
            .build()

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
        } else {
            startForeground(NOTIF_ID, notif)
        }
    }

    private fun dp(value: Int): Int {
        return (value * resources.displayMetrics.density).roundToInt()
    }

    private fun getDisplayMetrics(): DisplayMetrics {
        val metrics = DisplayMetrics()
        @Suppress("DEPRECATION")
        windowManager.defaultDisplay.getRealMetrics(metrics)
        return metrics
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
            longPressed = true
            val openApp = Intent(this@OverlayOcrService, MainActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            startActivity(openApp)
        }

        btn.setOnTouchListener { _: View, event: MotionEvent ->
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
                        val metrics = getDisplayMetrics()
                        params.x = (startX + dx).coerceIn(0, max(0, metrics.widthPixels - sizePx))
                        params.y = (startY + dy).coerceIn(0, max(0, metrics.heightPixels - sizePx))
                        try {
                            windowManager.updateViewLayout(btn, params)
                        } catch (_: Exception) {
                        }
                    }
                    true
                }

                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    mainHandler.removeCallbacks(longPressRunnable)
                    if (moved) {
                        val metrics = getDisplayMetrics()
                        val mid = (metrics.widthPixels - sizePx) / 2
                        params.x = if (params.x <= mid) 0 else max(0, metrics.widthPixels - sizePx)
                        prefs.overlayX = params.x
                        prefs.overlayY = params.y
                        try {
                            windowManager.updateViewLayout(btn, params)
                        } catch (_: Exception) {
                        }
                    } else if (!longPressed && event.actionMasked == MotionEvent.ACTION_UP) {
                        onFloatingButtonClicked()
                    }
                    true
                }

                else -> false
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
        updateButtonVisual(STATE_PAUSED)
        captureThread?.interrupt()
        captureThread = null
        clearAudioQueueAndStopPlayer()
    }

    private fun startOcrSession() {
        if (!currentState.compareAndSet(STATE_PAUSED, STATE_STARTING)) {
            return
        }
        updateButtonVisual(STATE_STARTING)
        needResetOcr.set(true)

        val worker = Thread {
            val ready = TermuxLauncher.ensureServerReady(
                context = this,
                prefs = prefs,
                maxWaitMs = 35000L,
                isCancelled = { destroyed.get() || currentState.get() == STATE_PAUSED }
            )
            if (destroyed.get() || currentState.get() == STATE_PAUSED) {
                return@Thread
            }
            if (ready.isFailure || ready.getOrNull() != true) {
                val msg = ready.exceptionOrNull()?.message ?: "Сервер Termux недоступен"
                showToast(msg)
                currentState.set(STATE_PAUSED)
                updateButtonVisual(STATE_PAUSED)
                return@Thread
            }

            currentState.set(STATE_ACTIVE)
            updateButtonVisual(STATE_ACTIVE)
            runCaptureLoop()
        }
        captureThread = worker
        worker.start()
    }

    private fun ensureVirtualDisplayMatchesScreen(): Boolean {
        val proj = mediaProjection ?: return false
        val metrics = getDisplayMetrics()
        val rawW = metrics.widthPixels
        val rawH = metrics.heightPixels
        val maxSide = max(rawW, rawH)
        val scale = if (maxSide > 1280) 1280f / maxSide.toFloat() else 1f
        val targetW = max(64, (rawW * scale).roundToInt())
        val targetH = max(64, (rawH * scale).roundToInt())

        if (virtualDisplay != null && imageReader != null && targetW == captureWidth && targetH == captureHeight) {
            return true
        }

        releaseVirtualDisplay()
        captureWidth = targetW
        captureHeight = targetH
        val reader = ImageReader.newInstance(targetW, targetH, PixelFormat.RGBA_8888, 2)
        val vd = proj.createVirtualDisplay(
            "tts_ocr_capture",
            targetW,
            targetH,
            metrics.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface,
            null,
            mainHandler
        )
        imageReader = reader
        virtualDisplay = vd
        return true
    }

    private fun releaseVirtualDisplay() {
        try {
            virtualDisplay?.release()
        } catch (_: Exception) {
        }
        virtualDisplay = null
        try {
            imageReader?.close()
        } catch (_: Exception) {
        }
        imageReader = null
        captureWidth = 0
        captureHeight = 0
    }

    private fun grabScreenJpeg(): ByteArray? {
        if (!ensureVirtualDisplayMatchesScreen()) {
            return null
        }
        val reader = imageReader ?: return null
        val image = reader.acquireLatestImage() ?: return null
        var rawBitmap: Bitmap? = null
        var croppedBitmap: Bitmap? = null
        return try {
            val plane = image.planes[0]
            val buffer = plane.buffer
            val pixelStride = plane.pixelStride
            val rowStride = plane.rowStride
            val rowPadding = rowStride - pixelStride * captureWidth
            val fullWidth = captureWidth + rowPadding / max(1, pixelStride)

            rawBitmap = Bitmap.createBitmap(fullWidth, captureHeight, Bitmap.Config.ARGB_8888)
            rawBitmap.copyPixelsFromBuffer(buffer)
            val finalBitmap = if (rowPadding > 0) {
                croppedBitmap = Bitmap.createBitmap(rawBitmap, 0, 0, captureWidth, captureHeight)
                croppedBitmap
            } else {
                rawBitmap
            }
            val out = ByteArrayOutputStream()
            finalBitmap.compress(Bitmap.CompressFormat.JPEG, 82, out)
            out.toByteArray()
        } finally {
            croppedBitmap?.recycle()
            rawBitmap?.recycle()
            image.close()
        }
    }

    private fun runCaptureLoop() {
        // Небольшая пауза, чтобы VirtualDisplay успел отрисовать первый кадр.
        try {
            Thread.sleep(220L)
        } catch (_: InterruptedException) {
            return
        }

        while (!destroyed.get() && currentState.get() == STATE_ACTIVE) {
            val tickStart = System.currentTimeMillis()
            try {
                val jpeg = grabScreenJpeg()
                if (jpeg != null) {
                    val resetFlag = needResetOcr.getAndSet(false)
                    val wavBytes = postOcrFrame(jpeg, resetFlag)
                    if (wavBytes != null && currentState.get() == STATE_ACTIVE) {
                        enqueueWavBytes(wavBytes)
                    }
                }
            } catch (_: InterruptedException) {
                break
            } catch (e: Exception) {
                if (currentState.get() == STATE_ACTIVE) {
                    showToast("Ошибка OCR/TTS: ${e.message}")
                    try {
                        Thread.sleep(1000L)
                    } catch (_: InterruptedException) {
                        break
                    }
                }
            }

            val elapsed = System.currentTimeMillis() - tickStart
            val sleepMs = max(80L, prefs.intervalMs - elapsed)
            try {
                Thread.sleep(sleepMs)
            } catch (_: InterruptedException) {
                break
            }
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
                while (wavQueue.size >= 2) {
                    wavQueue.removeFirst().delete()
                }
            }
            wavQueue.addLast(file)
            (audioLock as java.lang.Object).notifyAll()
        }
    }

    private fun clearAudioQueueAndStopPlayer() {
        synchronized(audioLock) {
            playbackGeneration++
            while (wavQueue.isNotEmpty()) {
                wavQueue.removeFirst().delete()
            }
            stopCurrentPlayerLocked()
            (audioLock as java.lang.Object).notifyAll()
        }
    }

    private fun stopCurrentPlayerLocked() {
        val mp = mediaPlayer ?: return
        mediaPlayer = null
        try {
            if (mp.isPlaying) {
                mp.stop()
            }
        } catch (_: Exception) {
        }
        try {
            mp.release()
        } catch (_: Exception) {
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
                try {
                    if (currentState.get() != STATE_ACTIVE) {
                        continue
                    }
                    val doneSignal = Object()
                    var finished = false
                    val mp = MediaPlayer().apply {
                        setAudioAttributes(
                            AudioAttributes.Builder()
                                .setUsage(AudioAttributes.USAGE_MEDIA)
                                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                                .build()
                        )
                        setDataSource(file.absolutePath)
                        setOnCompletionListener {
                            synchronized(doneSignal) {
                                finished = true
                                (doneSignal as java.lang.Object).notifyAll()
                            }
                        }
                        setOnErrorListener { _, _, _ ->
                            synchronized(doneSignal) {
                                finished = true
                                (doneSignal as java.lang.Object).notifyAll()
                            }
                            true
                        }
                        prepare()
                    }

                    val shouldStart = synchronized(audioLock) {
                        if (destroyed.get() || currentState.get() != STATE_ACTIVE || myGen != playbackGeneration) {
                            false
                        } else {
                            mediaPlayer = mp
                            true
                        }
                    }
                    if (!shouldStart) {
                        mp.release()
                        continue
                    }

                    mp.start()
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
                } catch (_: Exception) {
                } finally {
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
