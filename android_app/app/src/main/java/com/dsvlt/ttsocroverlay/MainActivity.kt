package com.dsvlt.ttsocroverlay

import android.Manifest
import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.pm.PackageManager
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.view.View
import android.view.ViewGroup
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import kotlin.math.roundToInt

class MainActivity : Activity() {

    companion object {
        private const val REQ_MEDIA_PROJECTION = 2001
        private const val REQ_NOTIF = 2002
        private const val REQ_TERMUX_PERM = 2003
    }

    private lateinit var prefs: Prefs
    private lateinit var statusText: TextView
    private lateinit var speedLabel: TextView
    private lateinit var crashTitle: TextView
    private lateinit var crashText: TextView
    private lateinit var btnCopyCrash: Button
    private lateinit var btnClearCrash: Button

    private val maleSpeakers = arrayOf("eugene", "aidar")
    private val maleLabels = arrayOf("eugene — Евгений (спокойный)", "aidar — Айдар (глубокий)")

    private val femaleSpeakers = arrayOf("xenia", "baya", "kseniya")
    private val femaleLabels = arrayOf("xenia — Ксения", "baya — Бая", "kseniya — Ксения-2")

    private val allSpeakers = arrayOf("eugene", "aidar", "xenia", "baya", "kseniya")
    private val allLabels = arrayOf(
        "eugene — Евгений (М)",
        "aidar — Айдар (М)",
        "xenia — Ксения (Ж)",
        "baya — Бая (Ж)",
        "kseniya — Ксения-2 (Ж)"
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        CrashLog.install(applicationContext)
        prefs = Prefs(this)

        val dp = resources.displayMetrics.density
        val pad = (16 * dp).roundToInt()

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
        }

        val title = TextView(this).apply {
            text = "Arknights TTS OCR v1.0.3 (Silero v5.6)"
            textSize = 20f
        }
        root.addView(title)

        statusText = TextView(this).apply {
            text = "Проверка прав и сервера..."
            setPadding(0, (8 * dp).roundToInt(), 0, (12 * dp).roundToInt())
        }
        root.addView(statusText)

        // Блок одноразовых разрешений и запуска Termux
        val btnOverlayPerm = Button(this).apply {
            text = "1. Выдать право «Поверх других окон»"
            setOnClickListener {
                val intent = Intent(
                    Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                    Uri.parse("package:$packageName")
                )
                startActivity(intent)
            }
        }
        root.addView(btnOverlayPerm)

        val btnTermuxPerm = Button(this).apply {
            text = "2. Разрешить автозапуск команд в Termux"
            setOnClickListener {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
                    requestPermissions(arrayOf(TermuxLauncher.RUN_COMMAND_PERMISSION), REQ_TERMUX_PERM)
                }
                Toast.makeText(
                    this@MainActivity,
                    "Если системный запрос не появился — откройте «Настройки приложения → Разрешения → Дополнительные».",
                    Toast.LENGTH_LONG
                ).show()
            }
        }
        root.addView(btnTermuxPerm)

        val btnAppDetails = Button(this).apply {
            text = "Настройки приложения (если не даётся RUN_COMMAND)"
            setOnClickListener {
                val intent = Intent(
                    Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                    Uri.parse("package:$packageName")
                )
                startActivity(intent)
            }
        }
        root.addView(btnAppDetails)

        val btnStartServer = Button(this).apply {
            text = "Проверить / Запустить сервер в Termux"
            setOnClickListener { triggerServerCheckAndStart() }
        }
        root.addView(btnStartServer)

        // Выбор голосов (1 М + 1 Ж + рассказчик)
        root.addView(makeSectionLabel("Голос для мужских персонажей:", dp))
        val spMale = makeSpinner(maleLabels, maleSpeakers.indexOf(prefs.maleSpeaker).coerceAtLeast(0)) { idx ->
            prefs.maleSpeaker = maleSpeakers[idx]
        }
        root.addView(spMale)

        root.addView(makeSectionLabel("Голос для женских персонажей:", dp))
        val spFemale = makeSpinner(femaleLabels, femaleSpeakers.indexOf(prefs.femaleSpeaker).coerceAtLeast(0)) { idx ->
            prefs.femaleSpeaker = femaleSpeakers[idx]
        }
        root.addView(spFemale)

        root.addView(makeSectionLabel("Голос рассказчика и неизвестных имён:", dp))
        val spNarrator = makeSpinner(allLabels, allSpeakers.indexOf(prefs.defaultSpeaker).coerceAtLeast(0)) { idx ->
            prefs.defaultSpeaker = allSpeakers[idx]
        }
        root.addView(spNarrator)

        // Скорость речи 0.80 .. 1.80
        speedLabel = TextView(this).apply {
            text = String.format("Скорость речи: %.2fx", prefs.speed)
            setPadding(0, (12 * dp).roundToInt(), 0, (4 * dp).roundToInt())
        }
        root.addView(speedLabel)

        val seekSpeed = SeekBar(this).apply {
            max = 100 // 0.80 + progress * 0.01 -> 0.80..1.80
            progress = ((prefs.speed - 0.80f) / 0.01f).roundToInt().coerceIn(0, 100)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                    val spd = 0.80f + p * 0.01f
                    prefs.speed = spd
                    speedLabel.text = String.format("Скорость речи: %.2fx", spd)
                }

                override fun onStartTrackingTouch(sb: SeekBar?) {}
                override fun onStopTrackingTouch(sb: SeekBar?) {}
            })
        }
        root.addView(seekSpeed)

        // Режим воспроизведения
        root.addView(makeSectionLabel("Поведение при появлении новой фразы:", dp))
        val rgMode = RadioGroup(this).apply {
            orientation = RadioGroup.VERTICAL
        }
        val rbQueue = RadioButton(this).apply {
            id = View.generateViewId()
            text = "Дочитывать текущую и ставить следующую в очередь"
        }
        val rbInterrupt = RadioButton(this).apply {
            id = View.generateViewId()
            text = "Прерывать старую фразу сразу при обновлении экрана"
        }
        rgMode.addView(rbQueue)
        rgMode.addView(rbInterrupt)
        rgMode.check(if (prefs.playbackMode == "interrupt") rbInterrupt.id else rbQueue.id)
        rgMode.setOnCheckedChangeListener { _, checkedId ->
            prefs.playbackMode = if (checkedId == rbInterrupt.id) "interrupt" else "queue"
        }
        root.addView(rgMode)

        // Главные кнопки управления плавающей кнопкой
        val btnShowOverlay = Button(this).apply {
            text = "Показать боковую кнопку OCR"
            setOnClickListener { requestOverlayAndProjection() }
        }
        val lpShow = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT
        ).apply {
            topMargin = (14 * dp).roundToInt()
        }
        root.addView(btnShowOverlay, lpShow)

        val btnHideOverlay = Button(this).apply {
            text = "Скрыть боковую кнопку"
            setOnClickListener {
                stopService(Intent(this@MainActivity, OverlayOcrService::class.java))
                Toast.makeText(this@MainActivity, "Боковая кнопка скрыта.", Toast.LENGTH_SHORT).show()
            }
        }
        root.addView(btnHideOverlay)

        // Блок диагностики последней ошибки
        crashTitle = makeSectionLabel("Последняя зафиксированная ошибка:", dp)
        root.addView(crashTitle)

        crashText = TextView(this).apply {
            textSize = 11f
            setPadding(0, (4 * dp).roundToInt(), 0, (6 * dp).roundToInt())
        }
        root.addView(crashText)

        btnCopyCrash = Button(this).apply {
            text = "Скопировать лог ошибки"
            setOnClickListener {
                val txt = CrashLog.read(this@MainActivity)
                if (txt.isNotEmpty()) {
                    val cm = getSystemService(CLIPBOARD_SERVICE) as ClipboardManager
                    cm.setPrimaryClip(ClipData.newPlainText("TTS_OCR Crash Log", txt))
                    Toast.makeText(this@MainActivity, "Лог ошибки скопирован.", Toast.LENGTH_SHORT).show()
                }
            }
        }
        root.addView(btnCopyCrash)

        btnClearCrash = Button(this).apply {
            text = "Очистить лог ошибки"
            setOnClickListener {
                CrashLog.clear(this@MainActivity)
                refreshCrashLog()
            }
        }
        root.addView(btnClearCrash)

        val scroll = ScrollView(this).apply { addView(root) }
        setContentView(scroll)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
                requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), REQ_NOTIF)
            }
        }
    }

    override fun onResume() {
        super.onResume()
        refreshStatus()
        refreshCrashLog()
    }

    private fun makeSectionLabel(text: String, dp: Float): TextView {
        return TextView(this).apply {
            this.text = text
            setPadding(0, (12 * dp).roundToInt(), 0, (4 * dp).roundToInt())
        }
    }

    private fun makeSpinner(labels: Array<String>, initialIdx: Int, onSelect: (Int) -> Unit): Spinner {
        return Spinner(this).apply {
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, labels)
            setSelection(initialIdx)
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(parent: AdapterView<*>?, view: View?, pos: Int, id: Long) {
                    onSelect(pos)
                }

                override fun onNothingSelected(parent: AdapterView<*>?) {}
            }
        }
    }

    private fun refreshCrashLog() {
        val log = CrashLog.read(this).trim()
        val vis = if (log.isNotEmpty()) View.VISIBLE else View.GONE
        crashTitle.visibility = vis
        crashText.visibility = vis
        btnCopyCrash.visibility = vis
        btnClearCrash.visibility = vis
        if (log.isNotEmpty()) {
            crashText.text = if (log.length > 1500) log.substring(0, 1500) + "\n..." else log
        }
    }

    private fun refreshStatus() {
        val hasOverlay = Settings.canDrawOverlays(this)
        val hasTermuxInstalled = TermuxLauncher.isTermuxInstalled(this)
        val hasRunCmd = TermuxLauncher.hasRunCommandPermission(this)

        Thread {
            val serverUp = TermuxLauncher.isServerHealthy(prefs.serverUrl, prefs.apiToken)
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                val sb = StringBuilder()
                sb.append("• Поверх других окон: ").append(if (hasOverlay) "ДА" else "НЕТ").append('\n')
                sb.append("• Termux установлен: ").append(if (hasTermuxInstalled) "ДА" else "НЕТ").append('\n')
                sb.append("• Право Termux RUN_COMMAND: ").append(if (hasRunCmd) "ДА" else "НЕТ").append('\n')
                sb.append("• Сервер ${prefs.serverUrl}: ").append(
                    if (serverUp) "РАБОТАЕТ" else "ВЫКЛЮЧЕН (запустится сам при нажатии кнопки)"
                )
                statusText.text = sb.toString()
            }
        }.start()
    }

    private fun triggerServerCheckAndStart() {
        Thread {
            if (TermuxLauncher.isServerHealthy(prefs.serverUrl, prefs.apiToken)) {
                runOnUiThread {
                    if (isFinishing || isDestroyed) return@runOnUiThread
                    Toast.makeText(this, "Сервер уже работает.", Toast.LENGTH_SHORT).show()
                    refreshStatus()
                }
                return@Thread
            }
            val res = TermuxLauncher.ensureServerReady(this, prefs, maxWaitMs = 55000L)
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                if (res.isSuccess && res.getOrNull() == true) {
                    Toast.makeText(this, "Сервер в Termux запущен и готов!", Toast.LENGTH_SHORT).show()
                } else {
                    val errObj = res.exceptionOrNull()
                    if (errObj != null) {
                        CrashLog.recordError(applicationContext, "triggerServerStart", errObj)
                    }
                    val err = errObj?.message ?: "Не удалось запустить Termux"
                    Toast.makeText(this, err, Toast.LENGTH_LONG).show()
                }
                refreshStatus()
                refreshCrashLog()
            }
        }.start()
    }

    private fun requestOverlayAndProjection() {
        if (!Settings.canDrawOverlays(this)) {
            Toast.makeText(this, "Сначала выдайте разрешение «Поверх других окон».", Toast.LENGTH_SHORT).show()
            val intent = Intent(
                Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:$packageName")
            )
            startActivity(intent)
            return
        }
        val mgr = getSystemService(MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        @Suppress("DEPRECATION")
        startActivityForResult(mgr.createScreenCaptureIntent(), REQ_MEDIA_PROJECTION)
    }

    @Deprecated("Handled for compatibility without AndroidX")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQ_MEDIA_PROJECTION) {
            if (resultCode == RESULT_OK && data != null) {
                val svc = Intent(this, OverlayOcrService::class.java).apply {
                    action = OverlayOcrService.ACTION_START
                    putExtra(OverlayOcrService.EXTRA_RESULT_CODE, resultCode)
                    putExtra(OverlayOcrService.EXTRA_DATA, data)
                }
                startForegroundService(svc)
                Toast.makeText(this, "Боковая кнопка показана. Нажмите её поверх YouTube.", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(this, "Захват экрана отменён.", Toast.LENGTH_SHORT).show()
            }
        }
    }
}
