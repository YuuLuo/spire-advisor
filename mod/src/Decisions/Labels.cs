using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rewards;
using SpireHost.Driver;

namespace SpireAdvisor.Decisions;

/// <summary>
/// All 16 official languages supported by Slay the Spire 2 / SpireHost / SpireNet.
/// </summary>
public enum UiLang
{
    En = 0,   // English (eng)
    Zhs = 1,  // Simplified Chinese (zhs)
    Zht = 2,  // Traditional Chinese (zht)
    Ko = 3,   // Korean (kor)
    Ja = 4,   // Japanese (jpn)
    De = 5,   // German (deu)
    Fr = 6,   // French (fra)
    Es = 7,   // Spanish (spa / esp)
    Pt = 8,   // Brazilian Portuguese (ptb)
    Ru = 9,   // Russian (rus)
    Pl = 10,  // Polish (pol)
    It = 11,  // Italian (ita)
    Tr = 12,  // Turkish (tur)
    Th = 13,  // Thai (tha)
    Id = 14,  // Indonesian (ind)
    Ar = 15,  // Arabic (ara)
}

/// <summary>
/// One readable line per legal action, with the game's own localized names (what the player sees on screen) and
/// direct 16-language localization of SpireNet's pure weight-attribution telemetry (zero rule-based prose).
/// </summary>
public static class Labels
{
    public static UiLang Current { get; private set; } = UiLang.En;
    public static bool Chinese = true;
    public static bool Korean;

    public static readonly (string Code, string DisplayName)[] LanguageOptions =
    {
        ("auto", "Auto"),
        ("eng", "English"),
        ("zhs", "简体中文"),
        ("zht", "繁體中文"),
        ("kor", "한국어"),
        ("jpn", "日本語"),
        ("deu", "Deutsch"),
        ("fra", "Français"),
        ("spa", "Español"),
        ("ptb", "Português (BR)"),
        ("rus", "Русский"),
        ("pol", "Polski"),
        ("ita", "Italiano"),
        ("tur", "Türkçe"),
        ("tha", "ไทย"),
        ("ind", "Bahasa Indonesia"),
        ("ara", "العربية"),
    };

    public static string LangCode => Current switch
    {
        UiLang.Zhs => "zhs",
        UiLang.Zht => "zht",
        UiLang.Ko => "kor",
        UiLang.Ja => "jpn",
        UiLang.De => "deu",
        UiLang.Fr => "fra",
        UiLang.Es => "spa",
        UiLang.Pt => "ptb",
        UiLang.Ru => "rus",
        UiLang.Pl => "pol",
        UiLang.It => "ita",
        UiLang.Tr => "tur",
        UiLang.Th => "tha",
        UiLang.Id => "ind",
        UiLang.Ar => "ara",
        _ => "eng",
    };

    /// <summary>STS2 FontManager 3-letter language code when font substitution is needed.</summary>
    public static string FontLangCode => Current == UiLang.Es ? "esp" : LangCode;

    public static UiLang ResolveCode(string? raw)
    {
        string c = (raw ?? "").Trim().Replace('_', '-').ToLowerInvariant();
        if (string.IsNullOrEmpty(c))
        {
            return UiLang.En;
        }
        return c switch
        {
            "zht" or "zh-tw" or "zh-hk" or "zh-mo" or "zh-hant" => UiLang.Zht,
            "zhs" or "zh" or "zh-cn" or "zh-sg" or "zh-hans" => UiLang.Zhs,
            "kor" or "ko" => UiLang.Ko,
            "jpn" or "ja" or "jp" => UiLang.Ja,
            "deu" or "ger" or "de" => UiLang.De,
            "fra" or "fre" or "fr" => UiLang.Fr,
            "spa" or "esp" or "es" => UiLang.Es,
            "ptb" or "por" or "pt" or "pt-br" or "pt-pt" => UiLang.Pt,
            "rus" or "ru" => UiLang.Ru,
            "pol" or "pl" => UiLang.Pl,
            "ita" or "it" => UiLang.It,
            "tur" or "tr" => UiLang.Tr,
            "tha" or "th" => UiLang.Th,
            "ind" or "id" or "in" => UiLang.Id,
            "ara" or "ar" => UiLang.Ar,
            "eng" or "en" => UiLang.En,
            _ => c.StartsWith("zh-tw", StringComparison.Ordinal) || c.StartsWith("zh-hk", StringComparison.Ordinal) || c.StartsWith("zh-hant", StringComparison.Ordinal) ? UiLang.Zht
                : c.StartsWith("zh", StringComparison.Ordinal) ? UiLang.Zhs
                : c.StartsWith("ko", StringComparison.Ordinal) ? UiLang.Ko
                : c.StartsWith("ja", StringComparison.Ordinal) ? UiLang.Ja
                : c.StartsWith("de", StringComparison.Ordinal) ? UiLang.De
                : c.StartsWith("fr", StringComparison.Ordinal) ? UiLang.Fr
                : c.StartsWith("es", StringComparison.Ordinal) ? UiLang.Es
                : c.StartsWith("pt", StringComparison.Ordinal) ? UiLang.Pt
                : c.StartsWith("ru", StringComparison.Ordinal) ? UiLang.Ru
                : c.StartsWith("pl", StringComparison.Ordinal) ? UiLang.Pl
                : c.StartsWith("it", StringComparison.Ordinal) ? UiLang.It
                : c.StartsWith("tr", StringComparison.Ordinal) ? UiLang.Tr
                : c.StartsWith("th", StringComparison.Ordinal) ? UiLang.Th
                : c.StartsWith("id", StringComparison.Ordinal) ? UiLang.Id
                : c.StartsWith("ar", StringComparison.Ordinal) ? UiLang.Ar
                : UiLang.En,
        };
    }

    /// <summary>
    /// Formats a model name with its training step (<c>vXXXXXX</c>) and optional protocol tag without duplicating
    /// an embedded step already present in the filename.
    /// </summary>
    public static string FormatModelVersion(string modelName, int version, string? protocolTag = null)
    {
        if (string.IsNullOrWhiteSpace(modelName))
        {
            return "";
        }
        string clean = modelName.Trim();
        string verTag = version > 0 ? $"v{version}" : "";
        bool hasVer = !string.IsNullOrEmpty(verTag)
            && clean.Contains(verTag, StringComparison.OrdinalIgnoreCase);
        string core = !string.IsNullOrEmpty(verTag) && !hasVer
            ? $"{clean} · {verTag}"
            : clean;
        return !string.IsNullOrEmpty(protocolTag) ? $"{core} [{protocolTag}]" : core;
    }

    /// <summary>
    /// Smart middle-ellipsis for very long checkpoint identifiers that ALWAYS preserves the leading character/mode
    /// prefix and the trailing <c>vXXXXXX</c> step suffix.
    /// </summary>
    public static string MiddleEllipsis(string text, int maxChars)
    {
        if (string.IsNullOrEmpty(text) || maxChars < 12 || text.Length <= maxChars)
        {
            return text;
        }
        int keepTail = Math.Min(20, (maxChars - 1) / 2);
        int keepHead = Math.Max(6, maxChars - 1 - keepTail);
        return text.Substring(0, keepHead) + "…" + text.Substring(text.Length - keepTail);
    }

    public static void Detect(string? setting)
    {
        string cfg = (setting ?? "auto").Trim();
        UiLang resolved;
        if (string.IsNullOrEmpty(cfg) || string.Equals(cfg, "auto", StringComparison.OrdinalIgnoreCase))
        {
            string gameLang = LocManager.Instance?.Language ?? "";
            resolved = !string.IsNullOrWhiteSpace(gameLang)
                ? ResolveCode(gameLang)
                : ResolveCode(CultureInfo.CurrentUICulture.Name);
        }
        else
        {
            resolved = ResolveCode(cfg);
        }
        Current = resolved;
        Chinese = resolved is UiLang.Zhs or UiLang.Zht;
        Korean = resolved == UiLang.Ko;
    }

    /// <summary>Re-detects language and returns true if the active UI language changed.</summary>
    public static bool Sync(string? setting)
    {
        UiLang prev = Current;
        Detect(setting);
        return Current != prev;
    }

    private static string S(
        string en, string zhs, string zht, string ko,
        string ja, string de, string fr, string es,
        string pt, string ru, string pl, string it,
        string tr, string th, string id, string ar) => Current switch
    {
        UiLang.Zhs => zhs,
        UiLang.Zht => zht,
        UiLang.Ko => ko,
        UiLang.Ja => ja,
        UiLang.De => de,
        UiLang.Fr => fr,
        UiLang.Es => es,
        UiLang.Pt => pt,
        UiLang.Ru => ru,
        UiLang.Pl => pl,
        UiLang.It => it,
        UiLang.Tr => tr,
        UiLang.Th => th,
        UiLang.Id => id,
        UiLang.Ar => ar,
        _ => en,
    };

    // =========================================================================
    // Shared HUD / TopBar / Highlighter / Settings UI Helpers (16 Languages)
    // =========================================================================

    public static string TopBarWinPrefix() => S(
        "Win", "胜率", "勝率", "승률",
        "勝率", "Sieg", "Victoire", "Victoria",
        "Vitória", "Победа", "Wygrana", "Vittoria",
        "Kazanma", "ชนะ", "Menang", "الفوز");

    public static void FormatMetrics(
        double? pwin,
        double? hp,
        double? floors,
        out string winText,
        out string hpText,
        out string floorsText)
    {
        string winLabel = S(
            "P(win)", "胜率", "勝率", "승률",
            "勝率", "Sieg%", "P(vict.)", "P(vict.)",
            "P(vit.)", "Победа", "Szansa", "P(vitt.)",
            "Kazanma", "โอกาสชนะ", "P(menang)", "الفوز");
        winText = pwin.HasValue
            ? $"{winLabel} {(pwin.Value * 100.0).ToString("0.0", CultureInfo.InvariantCulture)}%"
            : $"{winLabel} —";

        if (hp.HasValue)
        {
            string hpPct = (hp.Value * 100.0).ToString("0", CultureInfo.InvariantCulture);
            hpText = string.Format(
                CultureInfo.InvariantCulture,
                S(
                    "HP after {0}%", "战后HP {0}%", "戰後HP {0}%", "전투 후 HP {0}%",
                    "戦闘後HP {0}%", "TP danach {0}%", "PV après {0}%", "PV tras {0}%",
                    "PV após {0}%", "ОЗ после {0}%", "PW po {0}%", "PS dopo {0}%",
                    "Sonrası CP {0}%", "HP หลังสู้ {0}%", "HP sisa {0}%", "الصحة بعد {0}%"),
                hpPct);
        }
        else
        {
            hpText = "";
        }

        if (floors.HasValue)
        {
            string flVal = floors.Value.ToString("0.0", CultureInfo.InvariantCulture);
            floorsText = string.Format(
                CultureInfo.InvariantCulture,
                S(
                    "floors {0}", "剩余 {0} 层", "剩餘 {0} 層", "남은 층 {0}",
                    "残り {0} 階", "Ebenen {0}", "étages {0}", "pisos {0}",
                    "andares {0}", "этажей {0}", "piętra {0}", "piani {0}",
                    "kat {0}", "เหลือ {0} ชั้น", "lantai {0}", "طوابق {0}"),
                flVal);
        }
        else
        {
            floorsText = "";
        }
    }

    public static string FormatKeysHint(string detail, string toggle, string? explain, bool explainOn, bool explainDetailed)
    {
        string exHint = "";
        if (!string.IsNullOrEmpty(explain))
        {
            string state = !explainOn
                ? S("why:off", "解析:关", "解析:關", "근거:끔",
                    "根拠:切", "Grund:aus", "raison:off", "motivo:off",
                    "motivo:off", "прич.:выкл", "powód:wył", "motivo:off",
                    "neden:kapalı", "เหตุผล:ปิด", "alasan:off", "السبب:إيقاف")
                : explainDetailed
                    ? S("why+", "解析:详", "解析:詳", "근거+",
                        "根拠+", "Grund+", "raison+", "motivo+",
                        "motivo+", "прич.+", "powód+", "motivo+",
                        "neden+", "เหตุผล+", "alasan+", "السبب+")
                    : S("why", "解析", "解析", "근거",
                        "根拠", "Grund", "raison", "motivo",
                        "motivo", "причина", "powód", "motivo",
                        "neden", "เหตุผล", "alasan", "السبب");
            exHint = $"{explain} {state} · ";
        }
        string detWord = S(
            "details", "详情", "詳情", "상세",
            "詳細", "Details", "détails", "detalles",
            "detalhes", "детали", "szczegóły", "dettagli",
            "detay", "ละเอียด", "detail", "تفاصيل");
        string hideWord = S(
            "hide", "隐藏", "隱藏", "숨김",
            "非表示", "Ausbl.", "masquer", "ocultar",
            "ocultar", "скрыть", "ukryj", "nascondi",
            "gizle", "ซ่อน", "sembunyi", "إخفاء");
        return $"{exHint}{detail} {detWord} · {toggle} {hideWord}";
    }

    public static string FormatSettingsButton(string settingsKey, out string tooltip)
    {
        string word = S(
            "Settings", "设置", "設定", "설정",
            "設定", "Optionen", "Options", "Ajustes",
            "Ajustes", "Настройки", "Opcje", "Opzioni",
            "Ayarlar", "ตั้งค่า", "Setelan", "الإعدادات");
        tooltip = $"{word} ({settingsKey})";
        return $"⚙ {word}({settingsKey})";
    }

    public static string HighlightBadge(int role, int rank, bool auto, string pct)
    {
        if (role == 1)
        {
            return S(
                "target", "目标", "目標", "대상",
                "対象", "Ziel", "cible", "objetivo",
                "alvo", "цель", "cel", "bersaglio",
                "hedef", "เป้าหมาย", "target", "الهدف");
        }
        if (rank == 0)
        {
            string prefix = auto
                ? S("auto ", "自动 ", "自動 ", "자동 ",
                    "自動 ", "Auto ", "auto ", "auto ",
                    "auto ", "авто ", "auto ", "auto ",
                    "oto ", "อัตโนมัติ ", "auto ", "تلقائي ")
                : S("best ", "推荐 ", "推薦 ", "추천 ",
                    "推奨 ", "Top ", "choix ", "mejor ",
                    "melhor ", "лучш. ", "najl. ", "top ",
                    "öneri ", "แนะนำ ", "terbaik ", "الأفضل ");
            return prefix + pct;
        }
        return (rank + 1) + "  " + pct;
    }

    public static string FormatContextFloor(int act1Based, int totalFloor) => string.Format(
        CultureInfo.InvariantCulture,
        S(
            " · act {0} floor {1}", " · 第{0}幕 {1}层", " · 第{0}幕 {1}層", " · {0}막 {1}층",
            " · 第{0}幕 {1}階", " · Akt {0} Ebene {1}", " · acte {0} étage {1}", " · acto {0} piso {1}",
            " · ato {0} andar {1}", " · акт {0} этаж {1}", " · akt {0} piętro {1}", " · atto {0} piano {1}",
            " · perde {0} kat {1}", " · บท {0} ชั้น {1}", " · babak {0} lantai {1}", " · فصل {0} طابق {1}"),
        act1Based,
        totalFloor);

    public static string FormatContextCombat(int roundNumber, int? energy)
    {
        string turnPart = string.Format(
            CultureInfo.InvariantCulture,
            S(
                " · turn {0}", " · 回合 {0}", " · 回合 {0}", " · {0}턴",
                " · ターン {0}", " · Zug {0}", " · tour {0}", " · turno {0}",
                " · turno {0}", " · ход {0}", " · tura {0}", " · turno {0}",
                " · tur {0}", " · เทิร์น {0}", " · giliran {0}", " · دور {0}"),
            roundNumber);
        if (!energy.HasValue)
        {
            return turnPart;
        }
        string energyPart = string.Format(
            CultureInfo.InvariantCulture,
            S(
                " · energy {0}", " · 能量 {0}", " · 能量 {0}", " · 에너지 {0}",
                " · エナジー {0}", " · Energie {0}", " · énergie {0}", " · energía {0}",
                " · energia {0}", " · энергия {0}", " · energia {0}", " · energia {0}",
                " · enerji {0}", " · พลังงาน {0}", " · energi {0}", " · طاقة {0}"),
            energy.Value);
        return turnPart + energyPart;
    }

    public static string FormatContextPicked(int picked, int maxSelect) => string.Format(
        CultureInfo.InvariantCulture,
        S(
            " · picked {0}/{1}", " · 已选 {0}/{1}", " · 已選 {0}/{1}", " · 선택 {0}/{1}",
            " · 選択 {0}/{1}", " · gewählt {0}/{1}", " · choisi {0}/{1}", " · elegido {0}/{1}",
            " · escolhido {0}/{1}", " · выбрано {0}/{1}", " · wybrano {0}/{1}", " · scelto {0}/{1}",
            " · seçilen {0}/{1}", " · เลือก {0}/{1}", " · dipilih {0}/{1}", " · المختار {0}/{1}"),
        picked,
        maxSelect);

    public static string FormatCopiesSuffix(int count) => string.Format(
        CultureInfo.InvariantCulture,
        S(
            " ({0} copies)", "（同牌{0}张）", "（同牌{0}張）", " (동일 {0}장)",
            "（同カード{0}枚）", " ({0} Kopien)", " ({0} copies)", " ({0} copias)",
            " ({0} cópias)", " ({0} копии)", " ({0} szt.)", " ({0} copie)",
            " ({0} kopya)", " ({0} ใบ)", " ({0} salinan)", " ({0} نسخ)"),
        count);

    public static string FormatAutoAdvancedSuffix() => S(
        " · auto-advanced (not asked in training)",
        " · 自动推进（训练时不询问模型）",
        " · 自動推進（訓練時不詢問模型）",
        " · 자동 진행 (학습 시 미질의 구간)",
        " · 自動進行（学習時は非選択）",
        " · automatisch (im Training nicht abgefragt)",
        " · auto-avancé (non demandé à l'entraînement)",
        " · avance automático",
        " · avanço automático",
        " · автопереход",
        " · automatyczny krok",
        " · avanzamento automatico",
        " · otomatik ilerleme",
        " · ไปต่ออัตโนมัติ",
        " · lanjut otomatis",
        " · تقدم تلقائي");

    public static string FormatThinkingFooter(bool switchingModel) => switchingModel
        ? S("switching model…", "切换模型中…", "切換模型中…", "모델 전환 중…",
            "モデル切替中…", "Modellwechsel…", "changement de modèle…", "cambiando modelo…",
            "trocando modelo…", "смена модели…", "zmiana modelu…", "cambio modello…",
            "model değiştiriliyor…", "กำลังสลับโมเดล…", "mengganti model…", "جارٍ تبديل النموذج…")
        : S("thinking…", "推理中…", "推理中…", "추론 중…",
            "推論中…", "berechne…", "calcul…", "calculando…",
            "calculando…", "расчёт…", "obliczanie…", "calcolo…",
            "hesaplanıyor…", "กำลังคำนวณ…", "menghitung…", "جارٍ الحساب…");

    public static string FormatReadyStatus() => S(
        "AI server ready · waiting for a run",
        "本地 AI 已就绪 · 等待对局开始",
        "本地 AI 已就緒 · 等待對局開始",
        "AI 서버 준비 완료 · 게임 시작 대기 중",
        "AIサーバー準備完了 · プレイ開始待機中",
        "KI-Server bereit · warte auf Lauf",
        "Serveur IA prêt · en attente d'une partie",
        "Servidor IA listo · esperando partida",
        "Servidor IA pronto · aguardando partida",
        "ИИ-сервер готов · ожидание забега",
        "Serwer AI gotowy · oczekiwanie na grę",
        "Server IA pronto · in attesa di una partita",
        "YZ sunucusu hazır · oyun bekleniyor",
        "เซิร์ฟเวอร์ AI พร้อมแล้ว · รอเริ่มเกม",
        "Server AI siap · menunggu permainan",
        "خادم الذكاء جاهز · بانتظار بدء الجولة");

    public static string FormatMultiplayerUnsupported() => S(
        "multiplayer run: not supported",
        "多人对局：暂不支持",
        "多人對局：暫不支援",
        "멀티플레이 런: 미지원",
        "マルチプレイ：非対応",
        "Mehrspieler: nicht unterstützt",
        "multijoueur : non pris en charge",
        "multijugador: no compatible",
        "multijogador: não suportado",
        "мультиплеер: не поддерживается",
        "tryb wieloosobowy: nieobsługiwany",
        "multigiocatore: non supportato",
        "çok oyunculu: desteklenmiyor",
        "ผู้เล่นหลายคน: ไม่รองรับ",
        "multipemain: tidak didukung",
        "اللعب الجماعي: غير مدعوم");

    public static string FormatFooter(double entropy, double entropyNorm, int legalCount, int step, double encodeMs) =>
        string.Format(
            CultureInfo.InvariantCulture,
            S(
                "entropy {0:0.00} (norm {1:0.00}) · {2} legal · step {3} · encode {4:0.0} ms",
                "熵 {0:0.00} (归一 {1:0.00}) · 合法动作 {2} · 步 {3} · 编码 {4:0.0} ms",
                "熵 {0:0.00} (歸一 {1:0.00}) · 合法動作 {2} · 步 {3} · 編碼 {4:0.0} ms",
                "엔트로피 {0:0.00} (정규화 {1:0.00}) · 선택지 {2} · 스텝 {3} · 인코딩 {4:0.0} ms",
                "エントロピー {0:0.00} (正規化 {1:0.00}) · 合法手 {2} · 歩 {3} · 符号化 {4:0.0} ms",
                "Entropie {0:0.00} (norm {1:0.00}) · {2} Züge · Schritt {3} · {4:0.0} ms",
                "entropie {0:0.00} (norm {1:0.00}) · {2} coups · étape {3} · {4:0.0} ms",
                "entropía {0:0.00} (norm {1:0.00}) · {2} opciones · paso {3} · {4:0.0} ms",
                "entropia {0:0.00} (norm {1:0.00}) · {2} ações · passo {3} · {4:0.0} ms",
                "энтропия {0:0.00} (норм {1:0.00}) · ходов {2} · шаг {3} · {4:0.0} ms",
                "entropia {0:0.00} (norm {1:0.00}) · ruchy {2} · krok {3} · {4:0.0} ms",
                "entropia {0:0.00} (norm {1:0.00}) · {2} mosse · passo {3} · {4:0.0} ms",
                "entropi {0:0.00} (norm {1:0.00}) · {2} hamle · adım {3} · {4:0.0} ms",
                "เอนโทรปี {0:0.00} ({1:0.00}) · {2} ตัวเลือก · ก้าว {3} · {4:0.0} ms",
                "entropi {0:0.00} (norm {1:0.00}) · {2} aksi · langkah {3} · {4:0.0} ms",
                "إنتروبيا {0:0.00} ({1:0.00}) · {2} خيارات · خطوة {3} · {4:0.0} ms"),
            entropy, entropyNorm, legalCount, step, encodeMs);

    public static string OnOffPill(bool on) => on
        ? S("● ON", "● 开", "● 開", "● 켜짐", "● ON", "● EIN", "● OUI", "● SÍ", "● ATIVO", "● ВКЛ", "● WŁ.", "● ON", "● AÇIK", "● เปิด", "● ON", "● مفعل")
        : S("○ OFF", "○ 关", "○ 關", "○ 꺼짐", "○ OFF", "○ AUS", "○ NON", "○ NO", "○ OFF", "○ ВЫКЛ", "○ WYŁ.", "○ OFF", "○ KAPALI", "○ ปิด", "○ OFF", "○ معطل");

    public static void SettingsExplainLabels(
        string explainKey,
        out string whyToggle,
        out string detailedToggle,
        out string combatToggle,
        out string langTitle,
        out string autoLangLabel)
    {
        whyToggle = S(
            $"Why #1 ({explainKey})", $"首推解析 ({explainKey})", $"首推解析 ({explainKey})", $"추천 근거 ({explainKey})",
            $"推奨根拠 ({explainKey})", $"Grund #1 ({explainKey})", $"Raison #1 ({explainKey})", $"Motivo #1 ({explainKey})",
            $"Motivo #1 ({explainKey})", $"Причина ({explainKey})", $"Powód #1 ({explainKey})", $"Motivo #1 ({explainKey})",
            $"Neden #1 ({explainKey})", $"เหตุผล ({explainKey})", $"Alasan #1 ({explainKey})", $"السبب ({explainKey})");
        detailedToggle = S(
            "Detailed Why", "解析详细数值", "解析詳細數值", "상세 근거 (why+)",
            "詳細数値 (根拠+)", "Detail-Grund", "Raison détaillée", "Motivo detallado",
            "Motivo detalhado", "Подробно (why+)", "Szczegóły powodu", "Motivo dettagliato",
            "Detaylı Neden", "เหตุผลละเอียด", "Alasan Detail", "تفاصيل السبب");
        combatToggle = S(
            "Explain in Combat", "战斗中也显示解析", "戰鬥中也顯示解析", "전투 중 근거 표시",
            "戦闘中も表示", "Im Kampf zeigen", "Afficher en combat", "Mostrar en combate",
            "Mostrar em combate", "Показывать в бою", "Pokazuj w walce", "Mostra in combattimento",
            "Savaşta Göster", "แสดงในฉากต่อสู้", "Tampilkan di Tempur", "إظهار أثناء القتال");
        langTitle = S(
            "Language:", "界面语言:", "介面語言:", "표시 언어:",
            "表示言語:", "Sprache:", "Langue :", "Idioma:",
            "Idioma:", "Язык:", "Język:", "Lingua:",
            "Dil:", "ภาษา:", "Bahasa:", "اللغة:");
        autoLangLabel = S(
            "Auto (Game)", "跟随游戏", "跟隨遊戲", "게임 언어 자동",
            "ゲーム言語に追従", "Auto (Spiel)", "Auto (Jeu)", "Auto (Juego)",
            "Auto (Jogo)", "Авто (Игра)", "Auto (Gra)", "Auto (Gioco)",
            "Oto (Oyun)", "ตามภาษาเกม", "Auto (Game)", "تلقائي (اللعبة)");
    }

    // =========================================================================
    // Decision Kinds & Action Labels (16 Languages)
    // =========================================================================

    public static string Kind(DecisionKind k) => k switch
    {
        DecisionKind.Map => S("Map", "地图", "地圖", "지도", "マップ", "Karte", "Carte", "Mapa", "Mapa", "Карта", "Mapa", "Mappa", "Harita", "แผนที่", "Peta", "الخريطة"),
        DecisionKind.Combat => S("Combat", "战斗", "戰鬥", "전투", "戦闘", "Kampf", "Combat", "Combate", "Combate", "Бой", "Walka", "Combattimento", "Savaş", "การต่อสู้", "Pertempuran", "قتال"),
        DecisionKind.CardSelect => S("Card select", "选牌", "選牌", "카드 선택", "カード選択", "Kartenwahl", "Choix de carte", "Selección", "Seleção", "Выбор карт", "Wybór kart", "Scelta carte", "Kart seçimi", "เลือกการ์ด", "Pilih kartu", "اختيار بطاقة"),
        DecisionKind.Reward => S("Rewards", "奖励", "獎勵", "보상", "報酬", "Belohnung", "Récompenses", "Recompensas", "Recompensas", "Награды", "Nagrody", "Ricompense", "Ödüller", "รางวัล", "Hadiah", "المكافآت"),
        DecisionKind.CardReward => S("Card reward", "卡牌奖励", "卡牌獎勵", "카드 보상", "カード報酬", "Kartenbelohnung", "Récompense carte", "Recompensa", "Recompensa", "Награда-карта", "Karta-nagroda", "Carta premio", "Kart ödülü", "รางวัลการ์ด", "Hadiah kartu", "مكافأة بطاقة"),
        DecisionKind.Event => S("Event", "事件", "事件", "이벤트", "イベント", "Ereignis", "Événement", "Evento", "Evento", "Событие", "Wydarzenie", "Evento", "Olay", "เหตุการณ์", "Peristiwa", "حدث"),
        DecisionKind.Shop => S("Shop", "商店", "商店", "상점", "ショップ", "Laden", "Boutique", "Tienda", "Loja", "Магазин", "Sklep", "Negozio", "Dükkân", "ร้านค้า", "Toko", "المتجر"),
        DecisionKind.Rest => S("Rest site", "火堆", "營火", "휴식처", "休憩所", "Rastplatz", "Feu de camp", "Descanso", "Descanso", "Костёр", "Ognisko", "Falò", "Dinlenme", "จุดพัก", "Tempat istirahat", "موقع الراحة"),
        DecisionKind.Treasure => S("Treasure", "宝箱", "寶箱", "보물상자", "宝箱", "Schatz", "Trésor", "Tesoro", "Tesouro", "Сокровище", "Skarb", "Tesoro", "Hazine", "สมบัติ", "Harta", "كنز"),
        DecisionKind.Confirm => S("Confirm", "确认", "確認", "확인", "確認", "Bestätigen", "Confirmer", "Confirmar", "Confirmar", "Подтвердить", "Potwierdź", "Conferma", "Onayla", "ยืนยัน", "Konfirmasi", "تأكيد"),
        DecisionKind.Bundle => S("Bundle", "卡包", "卡包", "카드 묶음", "パック", "Paket", "Lot", "Paquete", "Pacote", "Набор", "Pakiet", "Pacchetto", "Paket", "ชุดการ์ด", "Bundel", "حزمة"),
        DecisionKind.Crystal => S("Crystal sphere", "水晶球", "水晶球", "수정 구슬", "水晶玉", "Kristallkugel", "Sphère", "Esfera", "Esfera", "Сфера", "Kula", "Sfera", "Kristal küre", "ลูกแก้ว", "Bola kristal", "كرة الكريستال"),
        _ => k.ToString(),
    };

    private static string PlayPrefix() => S(
        "Play ", "打出 ", "打出 ", "사용: ",
        "使用: ", "Spiele ", "Jouer ", "Jugar ",
        "Jogar ", "Сыграть ", "Zagraj ", "Gioca ",
        "Oyna: ", "เล่น ", "Mainkan ", "العب ");

    private static string TakePrefix() => S(
        "Take ", "选牌 ", "選牌 ", "획득: ",
        "獲得: ", "Nimm ", "Prendre ", "Tomar ",
        "Pegar ", "Взять ", "Weź ", "Prendi ",
        "Al: ", "รับ ", "Ambil ", "خذ ");

    private static string ClaimPrefix() => S(
        "Take ", "领取 ", "領取 ", "수령: ",
        "受取: ", "Nimm ", "Prendre ", "Recoger ",
        "Pegar ", "Забрать ", "Odbierz ", "Riscatta ",
        "Al: ", "รับ ", "Ambil ", "استلم ");

    private static string PickPrefix() => S(
        "Pick ", "选择 ", "選擇 ", "선택: ",
        "選択: ", "Wähle ", "Choisir ", "Elegir ",
        "Escolher ", "Выбрать ", "Wybierz ", "Scegli ",
        "Seç: ", "เลือก ", "Pilih ", "اختر ");

    private static string OptionWord() => S(
        "Option", "选项", "選項", "선택지",
        "選択肢", "Option", "Option", "Opción",
        "Opção", "Вариант", "Opcja", "Opzione",
        "Seçenek", "ตัวเลือก", "Opsi", "خيار");

    public static string Of(Decision d, int index)
    {
        LegalAction a = d.Actions[index];
        switch (a.Verb)
        {
            case Verb.EndTurn:
                return S("End turn", "结束回合", "結束回合", "턴 종료",
                    "ターン終了", "Zug beenden", "Fin du tour", "Fin de turno",
                    "Fim do turno", "Конец хода", "Koniec tury", "Fine turno",
                    "Turu bitir", "จบเทิร์น", "Akhiri giliran", "إنهاء الدور");
            case Verb.PlayCard:
                return PlayPrefix() + Card(a.Source.Card) + Target(d, a);
            case Verb.UsePotion:
            {
                PotionModel? p = PotionAt(a);
                string usePref = S("Use ", "喝下 ", "使用 ", "포션: ",
                    "ポーション: ", "Nutze ", "Utiliser ", "Usar ",
                    "Usar ", "Зелье: ", "Użyj ", "Usa ",
                    "Kullan: ", "ใช้ ", "Gunakan ", "استخدم ");
                return usePref + (p == null ? "?" : Text(p.Title)) + Target(d, a);
            }
            case Verb.DiscardPotion:
            {
                PotionModel? p = PotionAt(a);
                string discPref = S("Discard ", "丢弃 ", "丟棄 ", "버리기: ",
                    "破棄: ", "Abwerfen: ", "Jeter ", "Descartar ",
                    "Descartar ", "Выбросить ", "Odrzuć ", "Scarta ",
                    "At: ", "ทิ้ง ", "Buang ", "تخلص من ");
                return discPref + (p == null ? "?" : Text(p.Title));
            }
            case Verb.Travel:
            {
                MapPoint mp = a.Source.MapPoint;
                string goPref = S("Go ", "路线 ", "路線 ", "이동: ",
                    "移動: ", "Route ", "Aller ", "Ir ",
                    "Ir ", "Путь ", "Idź ", "Vai ",
                    "Git: ", "ไป ", "Jalan ", "اذهب ");
                string rowStr = string.Format(
                    CultureInfo.InvariantCulture,
                    S(" (row {0})", "（第{0}行）", "（第{0}行）", " ({0}행)",
                        "（{0}列目）", " (Reihe {0})", " (rang {0})", " (fila {0})",
                        " (linha {0})", " (ряд {0})", " (rząd {0})", " (riga {0})",
                        " (sıra {0})", " (แถว {0})", " (baris {0})", " (صف {0})"),
                    mp.coord.row + 1);
                return goPref + Side(d, mp) + " · " + PointType(mp.PointType) + rowStr;
            }
            case Verb.SelectCard:
            {
                string verb = d.Context is CardSelectContext sc ? SelectVerb(sc.Kind) : PickPrefix();
                if (d.Context is CardSelectContext sc2 && sc2.OptionCounts != null)
                {
                    int idx = a.Source.Index;
                    int total = idx >= 0 && idx < sc2.OptionCounts.Count ? sc2.OptionCounts[idx] : 1;
                    int taken = sc2.OptionPicked != null && idx >= 0 && idx < sc2.OptionPicked.Length ? sc2.OptionPicked[idx] : 0;
                    int rem = Math.Max(1, total - taken);
                    if (rem > 1)
                    {
                        string remStr = string.Format(
                            CultureInfo.InvariantCulture,
                            S(" ({0} left)", "（余{0}张）", "（餘{0}張）", " ({0}장 남음)",
                                "（残り{0}枚）", " ({0} übrig)", " ({0} rest.)", " ({0} rest.)",
                                " ({0} rest.)", " (ост. {0})", " (poz. {0})", " ({0} rim.)",
                                " ({0} kaldı)", " (เหลือ {0})", " (sisa {0})", " (متبقٍ {0})"),
                            rem);
                        return verb + Card(a.Source.Card) + remStr;
                    }
                }
                return verb + Card(a.Source.Card);
            }
            case Verb.ConfirmSelection:
                return S("Confirm", "确认选择", "確認選擇", "선택 완료",
                    "決定", "Bestätigen", "Confirmer", "Confirmar",
                    "Confirmar", "Подтвердить", "Potwierdź", "Conferma",
                    "Onayla", "ยืนยัน", "Konfirmasi", "تأكيد");
            case Verb.Cancel:
                return S("Cancel", "取消", "取消", "취소",
                    "キャンセル", "Abbrechen", "Annuler", "Cancelar",
                    "Cancelar", "Отмена", "Anuluj", "Annulla",
                    "İptal", "ยกเลิก", "Batal", "إلغاء");
            case Verb.Skip:
                return d.Kind switch
                {
                    DecisionKind.Treasure => S("Skip relic", "跳过遗物", "略過遺物", "유물 건너뛰기",
                        "レリックを見送る", "Relikt überspr.", "Passer relique", "Omitir reliquia",
                        "Pular relíquia", "Пропустить реликвию", "Pomiń relikt", "Salta reliquia",
                        "Kalıntıyı geç", "ข้ามเรลิก", "Lewati relik", "تخطي الأثر"),
                    DecisionKind.Bundle => S("Skip bundle", "跳过卡包", "略過卡包", "묶음 건너뛰기",
                        "パックを見送る", "Paket überspr.", "Passer lot", "Omitir paquete",
                        "Pular pacote", "Пропустить набор", "Pomiń pakiet", "Salta pacchetto",
                        "Paketi geç", "ข้ามชุดการ์ด", "Lewati bundel", "تخطي الحزمة"),
                    _ => S("Skip", "跳过", "略過", "건너뛰기",
                        "スキップ", "Überspringen", "Passer", "Omitir",
                        "Pular", "Пропустить", "Pomiń", "Salta",
                        "Geç", "ข้าม", "Lewati", "تخطي"),
                };
            case Verb.PickOfferCard:
                return TakePrefix() + Card(a.Source.Card);
            case Verb.Proceed:
                return d.Kind switch
                {
                    DecisionKind.Shop => S("Leave shop", "离开商店", "離開商店", "상점 나가기",
                        "店を出る", "Laden verlassen", "Quitter boutique", "Salir de tienda",
                        "Sair da loja", "Уйти из магазина", "Opuść sklep", "Esci dal negozio",
                        "Dükkândan çık", "ออกจากร้าน", "Keluar toko", "مغادرة المتجر"),
                    DecisionKind.Rest => S("Leave rest site", "离开火堆", "離開營火", "휴식처 떠나기",
                        "休憩所を出る", "Rastplatz verlassen", "Quitter feu", "Salir del descanso",
                        "Sair do descanso", "Уйти от костра", "Opuść ognisko", "Lascia falò",
                        "Dinlenmeden çık", "ออกจากจุดพัก", "Tinggalkan istirahat", "مغادرة الاستراحة"),
                    DecisionKind.Reward => S("Proceed (skip remaining)", "继续 (放弃剩余奖励)", "繼續 (放棄剩餘獎勵)", "계속 (남은 보상 건너뛰기)",
                        "進む（残りを放棄）", "Weiter (Rest überspr.)", "Continuer (ignorer reste)", "Continuar (omitir resto)",
                        "Continuar (pular resto)", "Далее (пропустить ост.)", "Dalej (pomiń resztę)", "Procedi (salta resto)",
                        "Devam (kalanı geç)", "ไปต่อ (ข้ามที่เหลือ)", "Lanjut (lewati sisa)", "متابعة (تخطي الباقي)"),
                    _ => S("Proceed", "继续", "繼續", "계속",
                        "進む", "Weiter", "Continuer", "Continuar",
                        "Continuar", "Далее", "Dalej", "Procedi",
                        "Devam", "ไปต่อ", "Lanjut", "متابعة"),
                };
            case Verb.OpenChest:
                return S("Open chest", "打开宝箱", "打開寶箱", "보물상자 열기",
                    "宝箱を開ける", "Truhe öffnen", "Ouvrir coffre", "Abrir cofre",
                    "Abrir baú", "Открыть сундук", "Otwórz skrzynię", "Apri baule",
                    "Sandığı aç", "เปิดหีบ", "Buka peti", "فتح الصندوق");
            case Verb.CrystalClick:
            {
                var cell = (MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent.CrystalSphereCell)a.Source.Object!;
                bool big = a.Aux == (int)MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent.CrystalSphereMinigame.CrystalSphereToolType.Big;
                string sizeTag = big
                    ? S(" (big)", "（大）", "（大）", " (대)", "（大）", " (groß)", " (grand)", " (grande)", " (grande)", " (бол.)", " (duży)", " (grande)", " (büyük)", " (ใหญ่)", " (besar)", " (كبير)")
                    : S(" (small)", "（小）", "（小）", " (소)", "（小）", " (klein)", " (petit)", " (peq.)", " (peq.)", " (мал.)", " (mały)", " (piccolo)", " (küçük)", " (เล็ก)", " (kecil)", " (صغير)");
                return string.Format(
                    CultureInfo.InvariantCulture,
                    S("Divine ({0},{1})", "占卜 第{0}行第{1}列", "占卜 第{0}行第{1}列", "점술 ({0}행 {1}열)",
                        "占い ({0},{1})", "Wahrsagen ({0},{1})", "Divination ({0},{1})", "Adivinar ({0},{1})",
                        "Adivinhar ({0},{1})", "Гадание ({0},{1})", "Wróżba ({0},{1})", "Divina ({0},{1})",
                        "Kehanet ({0},{1})", "ทำนาย ({0},{1})", "Ramal ({0},{1})", "عرافة ({0},{1})"),
                    cell.Y + 1, cell.X + 1) + sizeTag;
            }
            case Verb.ChooseOption:
                return Option(d, a);
            default:
                return a.Verb.ToString();
        }
    }

    private static string Option(Decision d, LegalAction a)
    {
        switch (a.Source.Kind)
        {
            case RefKind.Reward:
                return ClaimPrefix() + Reward(a.Source.Reward);
            case RefKind.CardRewardAlt:
            {
                CardRewardAlternative alt = a.Source.CardRewardAlt;
                return alt.OptionId == "Skip"
                    ? S("Skip card reward", "跳过卡牌奖励", "略過卡牌獎勵", "카드 보상 건너뛰기",
                        "カード報酬をスキップ", "Kartenbelohnung überspr.", "Passer récompense", "Omitir recompensa",
                        "Pular recompensa", "Пропустить карту", "Pomiń kartę", "Salta ricompensa",
                        "Kart ödülünü geç", "ข้ามรางวัลการ์ด", "Lewati hadiah kartu", "تخطي مكافأة البطاقة")
                    : alt.OptionId == "REROLL"
                        ? S("Reroll", "重新抽取", "重新抽取", "다시 뽑기",
                            "リロール", "Neu würfeln", "Relancer", "Volver a tirar",
                            "Rerrolar", "Переброс", "Przelosuj", "Rilancia",
                            "Yenile", "สุ่มใหม่", "Acak ulang", "إعادة السحب")
                        : Text(alt.Title);
            }
            case RefKind.ShopEntry:
                return S("Buy ", "购买 ", "購買 ", "구매: ",
                    "購入: ", "Kaufe ", "Acheter ", "Comprar ",
                    "Comprar ", "Купить ", "Kup ", "Compra ",
                    "Satın al: ", "ซื้อ ", "Beli ", "شراء ") + ShopEntry(a.Source.ShopEntry);
            case RefKind.RestOption:
            {
                RestSiteOption o = a.Source.RestOption;
                string localized = Text(o.Title);
                if (!string.IsNullOrEmpty(localized))
                {
                    return localized;
                }
                return o.OptionId switch
                {
                    "HEAL" => S("Rest", "休息", "休息", "휴식", "休憩", "Ausruhen", "Se reposer", "Descansar", "Descansar", "Отдых", "Odpocznij", "Riposa", "Dinlen", "พักผ่อน", "Istirahat", "راحة"),
                    "SMITH" => S("Smith", "锻造 (升级)", "鍛造 (升級)", "벼리기 (강화)", "鍛冶", "Schmieden", "Forger", "Forjar", "Forjar", "Ковать", "Kuj", "Forgia", "Demirci", "ตีเหล็ก", "Tempa", "حدادة"),
                    _ => o.OptionId,
                };
            }
            case RefKind.EventOption:
            {
                EventOption o = a.Source.EventOption;
                string title = Text(o.Title);
                return OptionWord() + " " + (a.Source.Index + 1) + ": " + (title.Length > 0 ? title : o.TextKey);
            }
            case RefKind.TreasureRelic:
                return ClaimPrefix() + Text(a.Source.Relic.Title);
            case RefKind.Bundle:
            {
                IReadOnlyList<CardModel> cards = (IReadOnlyList<CardModel>)a.Source.Object!;
                List<string> names = new List<string>(cards.Count);
                foreach (CardModel c in cards)
                {
                    names.Add(Card(c));
                }
                string bWord = S("Bundle ", "卡包 ", "卡包 ", "묶음 ", "パック ", "Paket ", "Lot ", "Paquete ", "Pacote ", "Набор ", "Pakiet ", "Pacchetto ", "Paket ", "ชุด ", "Bundel ", "حزمة ");
                return bWord + (a.Source.Index + 1) + ": " + string.Join(", ", names);
            }
            case RefKind.ConfirmChoice:
                return a.Source.Index == 1
                    ? S("Yes", "是", "是", "예", "はい", "Ja", "Oui", "Sí", "Sim", "Да", "Tak", "Sì", "Evet", "ใช่", "Ya", "نعم")
                    : S("No", "否", "否", "아니오", "いいえ", "Nein", "Non", "No", "Não", "Нет", "Nie", "No", "Hayır", "ไม่", "Tidak", "لا");
            default:
                return a.Source.ToString();
        }
    }

    private static string SelectVerb(CardSelectKind kind) => kind switch
    {
        CardSelectKind.HandUpgrade or CardSelectKind.DeckUpgrade => S(
            "Upgrade ", "升级 ", "升級 ", "강화: ",
            "強化: ", "Aufwerten: ", "Améliorer ", "Mejorar ",
            "Aprimorar ", "Улучшить ", "Ulepsz ", "Potenzia ",
            "Geliştir: ", "อัปเกรด ", "Tingkatkan ", "ترقية "),
        CardSelectKind.DeckTransform => S(
            "Transform ", "变化 ", "變化 ", "변화: ",
            "変化: ", "Verwandeln: ", "Transformer ", "Transformar ",
            "Transformar ", "Превратить ", "Przemień ", "Trasforma ",
            "Dönüştür: ", "แปรสภาพ ", "Ubah ", "تحويل "),
        CardSelectKind.DeckEnchant => S(
            "Enchant ", "附魔 ", "附魔 ", "인챈트: ",
            "エンチャント: ", "Verzaubern: ", "Enchanter ", "Encantar ",
            "Encantar ", "Зачаровать ", "Zaklnij ", "Incanta ",
            "Büyüle: ", "เสริมมนตร์ ", "Sihir ", "سحر "),
        CardSelectKind.DeckRemoval => S(
            "Remove ", "移除 ", "移除 ", "제거: ",
            "削除: ", "Entfernen: ", "Retirer ", "Eliminar ",
            "Remover ", "Удалить ", "Usuń ", "Rimuovi ",
            "Kaldır: ", "ลบ ", "Hapus ", "إزالة "),
        CardSelectKind.HandDiscard => S(
            "Discard ", "弃掉 ", "棄掉 ", "버리기: ",
            "捨てる: ", "Abwerfen: ", "Défausser ", "Descartar ",
            "Descartar ", "Сбросить ", "Odrzuć ", "Scarta ",
            "At: ", "ทิ้ง ", "Buang ", "نبذ "),
        _ => PickPrefix(),
    };

    public static string Card(CardModel? c)
    {
        if (c == null)
        {
            return "?";
        }
        try
        {
            return string.IsNullOrEmpty(c.Title) ? c.Id.Entry : c.Title;
        }
        catch
        {
            return c.Id?.Entry ?? "?";
        }
    }

    private static string Target(Decision d, LegalAction a)
    {
        if (a.Target.IsNone)
        {
            return "";
        }
        Creature c = a.Target.Creature;
        if (c.IsPlayer)
        {
            return " -> " + S(
                "self", "自己", "自己", "자신",
                "自分", "selbst", "soi", "uno mismo",
                "si mesmo", "себя", "siebie", "sé",
                "kendisi", "ตัวเอง", "diri", "النفس");
        }
        string name = c.Name;
        int same = 0, mine = 0;
        if (d.Context is CombatContext cc)
        {
            for (int i = cc.AllyCount; i < cc.Creatures.Count; i++)
            {
                if (cc.Creatures[i].Name == name)
                {
                    same++;
                    if (ReferenceEquals(cc.Creatures[i], c))
                    {
                        mine = same;
                    }
                }
            }
        }
        return " -> " + name + (same > 1 ? " #" + mine : "");
    }

    private static PotionModel? PotionAt(LegalAction a)
    {
        Player owner = a.Source.PotionOwner;
        int slot = a.Source.Index;
        return slot < owner.PotionSlots.Count ? owner.PotionSlots[slot] : null;
    }

    private static string Side(Decision d, MapPoint mp)
    {
        if (d.Context is not MapContext mc || mc.Travelable.Count <= 1)
        {
            return S("only", "唯一", "唯一", "단일", "唯一", "einzig", "unique", "único", "único", "единств.", "jedyna", "unico", "tek", "ทางเดียว", "satu", "الوحيد");
        }
        int n = mc.Travelable.Count, k = 0;
        for (int i = 0; i < n; i++)
        {
            if (mc.Travelable[i].coord.col < mp.coord.col)
            {
                k++;
            }
        }
        if (n == 2)
        {
            return k == 0
                ? S("left", "左", "左", "왼쪽", "左", "links", "gauche", "izq.", "esq.", "лево", "lewo", "sinistra", "sol", "ซ้าย", "kiri", "يسار")
                : S("right", "右", "右", "오른쪽", "右", "rechts", "droite", "der.", "dir.", "право", "prawo", "destra", "sağ", "ขวา", "kanan", "يمين");
        }
        if (n == 3)
        {
            return k == 0
                ? S("left", "左", "左", "왼쪽", "左", "links", "gauche", "izq.", "esq.", "лево", "lewo", "sinistra", "sol", "ซ้าย", "kiri", "يسار")
                : k == 1
                    ? S("middle", "中", "中", "가운데", "中央", "Mitte", "milieu", "centro", "meio", "центр", "środek", "centro", "orta", "กลาง", "tengah", "وسط")
                    : S("right", "右", "右", "오른쪽", "右", "rechts", "droite", "der.", "dir.", "право", "prawo", "destra", "sağ", "ขวา", "kanan", "يمين");
        }
        return string.Format(
            CultureInfo.InvariantCulture,
            S("#{0} from left", "左起第{0}个", "左起第{0}個", "왼쪽 {0}번째",
                "左から{0}番目", "{0}. v. links", "#{0} à gauche", "#{0} izq.",
                "#{0} esq.", "#{0} слева", "#{0} z lewej", "#{0} da sin.",
                "soldan {0}.", "ซ้ายที่ {0}", "#{0} kiri", "#{0} من اليسار"),
            k + 1);
    }

    private static string PointType(MapPointType t) => t switch
    {
        MapPointType.Unknown => S("?", "未知", "未知", "미지(?)", "？", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?"),
        MapPointType.Shop => Kind(DecisionKind.Shop),
        MapPointType.Treasure => Kind(DecisionKind.Treasure),
        MapPointType.RestSite => Kind(DecisionKind.Rest),
        MapPointType.Monster => S("Monster", "普通怪", "普通怪", "일반 적", "通常敵", "Monster", "Monstre", "Monstruo", "Monstro", "Враг", "Wróg", "Mostro", "Canavar", "มอนสเตอร์", "Monster", "وحش"),
        MapPointType.Elite => S("Elite", "精英", "菁英", "엘리트", "エリート", "Elite", "Élite", "Élite", "Elite", "Элита", "Elita", "Élite", "Elit", "อีลีท", "Elit", "نخبة"),
        MapPointType.Boss => S("Boss", "Boss", "首領", "보스", "ボス", "Boss", "Boss", "Jefe", "Chefe", "Босс", "Boss", "Boss", "Boss", "บอส", "Bos", "زعيم"),
        MapPointType.Ancient => S("Ancient", "古神", "古神", "고대 존재", "古の存在", "Uralter", "Ancien", "Ancestral", " Ancião", "Древний", "Pradawny", "Antico", "Kadim", "โบราณ", "Kuno", "قديم"),
        _ => t.ToString(),
    };

    private static string Reward(Reward r) => r switch
    {
        GoldReward g => g.Amount + S(" gold", " 金币", " 金幣", " 골드", " ゴールド", " Gold", " or", " oro", " ouro", " золота", " złota", " oro", " altın", " ทอง", " emas", " ذهب"),
        PotionReward p when p.Potion != null => Text(p.Potion.Title),
        RelicReward rr when rr.Relic != null => Text(rr.Relic.Title),
        CardReward => Kind(DecisionKind.CardReward),
        SpecialCardReward s when s._card != null => Card(s._card),
        CardRemovalReward => S("card removal", "移除一张牌", "移除一張牌", "카드 제거", "カード削除", "Kartenentfernung", "retrait de carte", "eliminar carta", "remoção de carta", "удаление карты", "usunięcie karty", "rimozione carta", "kart kaldırma", "ลบการ์ด", "hapus kartu", "إزالة بطاقة"),
        CardUpgradeReward => S("card upgrade", "升级一张牌", "升級一張牌", "카드 강화", "カード強化", "Kartenaufwertung", "amélioration", "mejorar carta", "aprimorar carta", "улучшение карты", "ulepszenie karty", "potenziamento", "kart geliştirme", "อัปเกรดการ์ด", "tingkatkan kartu", "ترقية بطاقة"),
        _ => r.GetType().Name,
    };

    private static string ShopEntry(MerchantEntry e)
    {
        string what = e switch
        {
            MerchantCardEntry ce when ce.CreationResult != null => Card(ce.CreationResult.Card),
            MerchantRelicEntry re when re.Model != null => Text(re.Model.Title),
            MerchantPotionEntry pe when pe.Model != null => Text(pe.Model.Title),
            MerchantCardRemovalEntry => S("card removal", "移除卡牌服务", "移除卡牌服務", "카드 제거 서비스", "カード削除", "Kartenentfernung", "retrait de carte", "eliminar carta", "remoção de carta", "удаление карты", "usunięcie karty", "rimozione carta", "kart kaldırma", "บริการลบการ์ด", "layanan hapus kartu", "خدمة إزالة بطاقة"),
            _ => e.GetType().Name,
        };
        return what + " (" + e.Cost + S("g", "金", "金", "G", "G", "G", "o", "o", "o", "з", "zł", "o", "A", "G", "g", "ذ") + ")";
    }

    private static string Text(LocString? s)
    {
        if (s == null || s.IsEmpty)
        {
            return "";
        }
        string t;
        try
        {
            t = s.GetFormattedText();
        }
        catch
        {
            try
            {
                t = s.GetRawText() ?? s.LocEntryKey ?? "";
            }
            catch
            {
                t = s.LocEntryKey ?? "";
            }
        }
        if (string.IsNullOrEmpty(t))
        {
            return "";
        }
        System.Text.StringBuilder sb = new System.Text.StringBuilder(t.Length);
        int depth = 0;
        foreach (char ch in t)
        {
            if (ch == '[')
            {
                depth++;
                continue;
            }
            if (ch == ']' && depth > 0)
            {
                depth--;
                continue;
            }
            if (depth == 0)
            {
                sb.Append(ch);
            }
        }
        return sb.ToString().Trim();
    }

    private static string? LocalizeTableEntry(string table, string entryKey)
    {
        try
        {
            LocManager? loc = LocManager.Instance;
            if (loc?._tables != null && loc._tables.TryGetValue(table, out LocTable? t) && t.HasEntry(entryKey))
            {
                string res = Text(new LocString(table, entryKey));
                if (!string.IsNullOrEmpty(res))
                {
                    return res;
                }
            }
        }
        catch { }
        return null;
    }

    public static string NormalizeCharacterId(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw))
        {
            return "";
        }
        string up = raw.Trim().ToUpperInvariant();
        return up switch
        {
            "IRONCLAD" or "THE_IRONCLAD" or "WARRIOR" => "IRONCLAD",
            "SILENT" or "THE_SILENT" => "SILENT",
            "DEFECT" or "THE_DEFECT" or "ROBOT" => "DEFECT",
            "FOOL" or "THE_FOOL" => "FOOL",
            "REGENT" or "THE_REGENT" => "REGENT",
            "NECROBINDER" or "THE_NECROBINDER" or "NECRO" => "NECROBINDER",
            _ => up,
        };
    }

    public static string CharacterName(string? canonicalId)
    {
        string id = NormalizeCharacterId(canonicalId);
        if (!string.IsNullOrEmpty(id))
        {
            string fromGame = LocalizeModel("CHARACTER", id);
            if (!string.IsNullOrEmpty(fromGame) && !string.Equals(fromGame, id, StringComparison.OrdinalIgnoreCase))
            {
                return fromGame;
            }
        }
        return id switch
        {
            "IRONCLAD" => S("Ironclad", "铁甲战士", "鐵甲戰士", "아이언클래드", "アイアンクラッド", "Eiserner", "Soldat de fer", "Blindado", "Blindado", "Латоносец", "Pancernik", "Guerriero", "Demirzırh", "ไอรอนแคลด", "Ironclad", "المدرع"),
            "SILENT" => S("Silent", "静默猎手", "靜默獵手", "사일런트", "サイレント", "Stille", "Silencieuse", "Silenciosa", "Silenciosa", "Безмолвная", "Milcząca", "Silenziosa", "Sessiz", "ไซเลนต์", "Silent", "الصامتة"),
            "DEFECT" or "ROBOT" => S("Defect", "故障机器人", "故障機器人", "디펙트", "ディフェクト", "Defekt", "Défectueux", "Defecto", "Defeituoso", "Дефект", "Defekt", "Difetto", "Kusurlu", "ดีเฟกต์", "Defect", "المعيب"),
            "FOOL" => S("Fool", "愚者", "愚者", "풀", "フール", "Narr", "Fou", "Bufón", "Tolo", "Шут", "Głupiec", "Folle", "Soytarı", "ฟูล", "Fool", "الأحمق"),
            "REGENT" => S("Regent", "储君", "儲君", "리젠트", "リージェント", "Regent", "Régent", "Regente", "Regente", "Регент", "Regent", "Reggente", "Naip", "รีเจนต์", "Regent", "الوصي"),
            "NECROBINDER" => S("Necrobinder", "亡灵契约师", "亡靈契約師", "네크로바인더", "ネクロバインダー", "Nekrobinder", "Nécro-lieur", "Necromante", "Necrovinculador", "Некромант", "Nekrowiąz", "Necrovincolatore", "Ölübağlayan", "เนโครไบน์เดอร์", "Necrobinder", "رابط الموتى"),
            "" => S("Unknown", "未知角色", "未知角色", "알 수 없음", "不明", "Unbekannt", "Inconnu", "Desconocido", "Desconhecido", "Неизвестно", "Nieznana", "Sconosciuto", "Bilinmeyen", "ไม่ทราบ", "Tak dikenal", "غير معروف"),
            _ => id,
        };
    }

    private static Dictionary<(string Cat, string Entry), AbstractModel>? _modelByEntry;

    private static string LocalizeModel(string gameCategory, string? entryKey)
    {
        if (string.IsNullOrEmpty(entryKey) || entryKey[0] == '#')
        {
            return entryKey ?? "?";
        }
        try
        {
            if (_modelByEntry == null)
            {
                Dictionary<(string, string), AbstractModel> map = new Dictionary<(string, string), AbstractModel>();
                foreach (AbstractModel m in ModelDb.All)
                {
                    if (m?.Id != null && !string.IsNullOrEmpty(m.Id.Category) && !string.IsNullOrEmpty(m.Id.Entry))
                    {
                        map[(m.Id.Category, m.Id.Entry)] = m;
                    }
                }
                if (map.Count > 0)
                {
                    _modelByEntry = map;
                }
            }
            if (_modelByEntry != null && _modelByEntry.TryGetValue((gameCategory, entryKey), out AbstractModel? found))
            {
                string title = found switch
                {
                    CardModel c => Card(c),
                    RelicModel r => Text(r.Title),
                    PotionModel p => Text(p.Title),
                    PowerModel pw => Text(pw.Title),
                    MonsterModel mo => Text(mo.Title),
                    OrbModel ob => Text(ob.Title),
                    CharacterModel ch => Text(ch.Title),
                    EncounterModel enc => Text(enc.Title),
                    _ => "",
                };
                if (!string.IsNullOrEmpty(title))
                {
                    return title;
                }
            }
        }
        catch { }
        return entryKey;
    }

    private static string CleanAltActionName(string s, int maxChars = 26)
    {
        if (string.IsNullOrEmpty(s))
        {
            return "#2";
        }
        string t = s.Trim();
        string optPref = OptionWord() + " ";
        if (t.StartsWith(optPref, StringComparison.Ordinal)
            || t.StartsWith("Option ", StringComparison.Ordinal)
            || t.StartsWith("选项 ", StringComparison.Ordinal))
        {
            int colon = t.IndexOf(':');
            if (colon > 0 && colon + 1 < t.Length)
            {
                t = t.Substring(colon + 1).Trim();
            }
        }
        else
        {
            string playPref = PlayPrefix();
            string takePref = TakePrefix();
            string claimPref = ClaimPrefix();
            if (!string.IsNullOrEmpty(playPref) && t.StartsWith(playPref, StringComparison.Ordinal))
            {
                t = t.Substring(playPref.Length).TrimStart();
            }
            else if (!string.IsNullOrEmpty(takePref) && t.StartsWith(takePref, StringComparison.Ordinal))
            {
                t = t.Substring(takePref.Length).TrimStart();
            }
            else if (!string.IsNullOrEmpty(claimPref) && t.StartsWith(claimPref, StringComparison.Ordinal))
            {
                t = t.Substring(claimPref.Length).TrimStart();
            }
            else if (t.StartsWith("Play ", StringComparison.Ordinal))
            {
                t = t.Substring(5);
            }
            else if (t.StartsWith("打出 ", StringComparison.Ordinal))
            {
                t = t.Substring(3);
            }
        }
        if (t.Length > maxChars)
        {
            t = t.Substring(0, maxChars - 1).TrimEnd() + "…";
        }
        return t;
    }

    // =========================================================================
    // Pure Weight-Attribution HUD Formatter (16 Languages, Zero Prose)
    // =========================================================================

    public static string? FormatExplain(JsonObject? explain, IReadOnlyList<string> actionLabels, bool detailed)
    {
        if (explain == null)
        {
            return null;
        }
        int topRow = JInt(explain, "top_row", 0);
        string?[] multi = FormatExplanations(explain, actionLabels, new[] { topRow }, detailed);
        return multi.Length > 0 ? multi[0] : null;
    }

    public static string?[] FormatExplanations(
        JsonObject? explain,
        IReadOnlyList<string> actionLabels,
        IReadOnlyList<int> hudActionRows,
        bool detailed)
    {
        int slots = hudActionRows?.Count ?? 0;
        string?[] result = new string?[slots];
        if (explain == null || slots == 0)
        {
            return result;
        }

        string? uxRule = (string?)explain["ux_rule"];
        if (uxRule == "poison_lethal")
        {
            string poisonName = LocalizeModel("POWER", "POISON_POWER");
            if (string.IsNullOrEmpty(poisonName) || poisonName == "POISON_POWER")
            {
                poisonName = S("Poison", "中毒", "中毒", "중독", "毒", "Gift", "Poison", "Veneno", "Veneno", "Яд", "Trucizna", "Veleno", "Zehir", "พิษ", "Racun", "سم");
            }
            result[0] = $"💡 {EnemyLabel()} [{poisonName}]";
            return result;
        }

        double? explainMs = JDoubleOpt(explain, "explain_ms");

        if (explain["candidates"] is JsonArray candsArr && candsArr.Count > 0)
        {
            for (int ci = 0; ci < candsArr.Count; ci++)
            {
                if (candsArr[ci] is not JsonObject candObj) continue;
                int cRow = JInt(candObj, "row", -1);
                if (cRow < 0) continue;
                for (int hi = 0; hi < slots; hi++)
                {
                    if (hudActionRows![hi] == cRow && string.IsNullOrEmpty(result[hi]))
                    {
                        result[hi] = FormatCandidateTelemetry(
                            candObj,
                            isPrimary: hi == 0,
                            actionLabels,
                            hi == 0 ? explainMs : null,
                            detailed);
                        break;
                    }
                }
            }
            return result;
        }

        // Backward-compatible single-candidate payload fallback
        int altRow = JInt(explain, "alt_row", -1);
        if (altRow < 0)
        {
            return result;
        }
        JsonObject synth = new JsonObject
        {
            ["row"] = JInt(explain, "top_row", 0),
            ["rival_row"] = altRow,
            ["gap_logit"] = JDouble(explain, "gap_logit"),
            ["outcome"] = explain["outcome"]?.DeepClone(),
            ["factors"] = explain["factors"]?.DeepClone(),
        };
        result[0] = FormatCandidateTelemetry(synth, isPrimary: true, actionLabels, explainMs, detailed);
        return result;
    }

    private static string? FormatCandidateTelemetry(
        JsonObject cand,
        bool isPrimary,
        IReadOnlyList<string> actionLabels,
        double? explainMs,
        bool detailed)
    {
        int candRow = JInt(cand, "row", 0);
        int rivalRow = JInt(cand, "rival_row", -1);
        if (rivalRow < 0)
        {
            return null;
        }
        string pick = (candRow >= 0 && candRow < actionLabels.Count)
            ? CleanAltActionName(actionLabels[candRow], 24)
            : (isPrimary ? "#1" : "#2");
        string rival = rivalRow < actionLabels.Count
            ? CleanAltActionName(actionLabels[rivalRow], 24)
            : (isPrimary ? "#2" : "#1");
        double gap = JDouble(cand, "gap_logit");
        string? headNums = BuildRawHeadTelemetry(cand["outcome"] as JsonObject, isPrimary, detailed);

        if (detailed)
        {
            return FormatVerboseTelemetry(cand, isPrimary, pick, rival, gap, headNums);
        }

        BuildEntityTelemetry(
            cand["factors"] as JsonArray,
            rival,
            detailed: false,
            maxItems: isPrimary ? 3 : 2,
            out string? directJoin,
            out string? penalizeJoin);

        List<string> parts = new List<string>(2);
        if (!string.IsNullOrEmpty(directJoin))
        {
            parts.Add(directJoin!);
        }
        else if (isPrimary && !string.IsNullOrEmpty(penalizeJoin))
        {
            parts.Add(penalizeJoin!);
        }

        if (!string.IsNullOrEmpty(headNums))
        {
            parts.Add(headNums!);
        }

        if (parts.Count == 0)
        {
            return null;
        }

        string prefix = isPrimary ? "💡 " : "↳ ";
        return prefix + string.Join("  ·  ", parts);
    }

    private static string MarginWord() => S(
        "margin", "分差", "分差", "점수차",
        "スコア差", "Abstand", "écart", "margen",
        "margem", "разница", "różnica", "margine",
        "fark", "ส่วนต่าง", "selisih", "الفرق");

    private static string BaseWord() => S(
        "base", "基础", "基礎", "기본 체급",
        "基礎値", "Basis", "base", "base",
        "base", "база", "baza", "base",
        "taban", "พื้นฐาน", "dasar", "الأساس");

    private static string PlusGroupHeader(string pick) => string.Format(
        CultureInfo.InvariantCulture,
        S(
            "  ▸ Adds support for [{0}] (+)",
            "  ▸ 增强 [{0}] 依据 (+)",
            "  ▸ 增強 [{0}] 依據 (+)",
            "  ▸ [{0}]에 근거를 더해주는 것 (+)",
            "  ▸ [{0}] の根拠を強める要素 (+)",
            "  ▸ Stärkt [{0}] (+)",
            "  ▸ Renforce [{0}] (+)",
            "  ▸ Refuerza [{0}] (+)",
            "  ▸ Reforça [{0}] (+)",
            "  ▸ Усиливает [{0}] (+)",
            "  ▸ Wzmacnia [{0}] (+)",
            "  ▸ Rafforza [{0}] (+)",
            "  ▸ [{0}] gerekçesini güçlendiren (+)",
            "  ▸ เสริมน้ำหนักให้ [{0}] (+)",
            "  ▸ Memperkuat [{0}] (+)",
            "  ▸ يعزز اختيار [{0}] (+)"),
        pick);

    private static string MinusGroupHeader(string pick) => string.Format(
        CultureInfo.InvariantCulture,
        S(
            "  ▸ Weakens support for [{0}] (-)",
            "  ▸ 削弱 [{0}] 依据 (-)",
            "  ▸ 削弱 [{0}] 依據 (-)",
            "  ▸ [{0}]의 근거를 약하게 하는 것 (-)",
            "  ▸ [{0}] の根拠を弱める要素 (-)",
            "  ▸ Schwächt [{0}] (-)",
            "  ▸ Affaiblit [{0}] (-)",
            "  ▸ Debilita [{0}] (-)",
            "  ▸ Enfraquece [{0}] (-)",
            "  ▸ Ослабляет [{0}] (-)",
            "  ▸ Osłabia [{0}] (-)",
            "  ▸ Indebolisce [{0}] (-)",
            "  ▸ [{0}] gerekçesini zayıflatan (-)",
            "  ▸ ลดน้ำหนักของ [{0}] (-)",
            "  ▸ Melemahkan [{0}] (-)",
            "  ▸ يضعف اختيار [{0}] (-)"),
        pick);

    private static string? FormatVerboseTelemetry(
        JsonObject cand,
        bool isPrimary,
        string pick,
        string rival,
        double gap,
        string? headNums)
    {
        JsonArray? probes = cand["top_probes"] as JsonArray;
        if (probes == null || probes.Count == 0)
        {
            probes = cand["factors"] as JsonArray;
        }

        int cap = isPrimary ? 5 : 4;
        string marginWord = MarginWord();
        string gapS = SignedF2(gap);
        double? basePick = JDoubleOpt(cand, "base_pick_logit");
        double? baseRival = JDoubleOpt(cand, "base_rival_logit");
        double? baseGap = JDoubleOpt(cand, "base_gap_logit");
        string baseBit = "";
        if (basePick.HasValue && baseRival.HasValue)
        {
            baseBit = $" ({BaseWord()} {SignedF2(basePick.Value)} vs {SignedF2(baseRival.Value)})";
        }
        else if (baseGap.HasValue)
        {
            baseBit = $" ({BaseWord()} {SignedF2(baseGap.Value)})";
        }
        string gapPhrase = $"{marginWord} {gapS}{baseBit}";
        string prefix = isPrimary ? "💡 " : "↳ ";
        string headLine = $"{prefix}[vs {rival} · {gapPhrase}]";
        if (!string.IsNullOrEmpty(headNums))
        {
            headLine += $"  {headNums}";
        }

        List<string> posLines = new List<string>(cap);
        List<string> negLines = new List<string>(cap);
        int addedProbes = 0;
        if (probes != null)
        {
            for (int i = 0; i < probes.Count && addedProbes < cap; i++)
            {
                if (probes[i] is not JsonObject p) continue;
                double imp = JDouble(p, "impact");
                if (Math.Abs(imp) < 0.01) continue;

                string desc = DescribeEntityFactor(p);
                if (string.IsNullOrEmpty(desc)) continue;

                string impStr = (imp >= 0 ? "+" : "") + F2(imp);
                string bullet = $"    · {desc}  {impStr}";
                if (imp >= 0)
                {
                    posLines.Add(bullet);
                }
                else
                {
                    negLines.Add(bullet);
                }
                addedProbes++;
            }
        }

        if (addedProbes == 0 && string.IsNullOrEmpty(headNums) && string.IsNullOrEmpty(baseBit))
        {
            return null;
        }

        List<string> lines = new List<string>(1 + addedProbes + 2) { headLine };
        if (posLines.Count > 0)
        {
            lines.Add(PlusGroupHeader(pick));
            lines.AddRange(posLines);
        }
        if (negLines.Count > 0)
        {
            lines.Add(MinusGroupHeader(pick));
            lines.AddRange(negLines);
        }
        return string.Join("\n", lines);
    }

    private static string F1(double v) => v.ToString("0.0", CultureInfo.InvariantCulture);
    private static string F2(double v) => v.ToString("0.00", CultureInfo.InvariantCulture);
    private static string SignedF2(double v) => Math.Abs(v) < 0.005 ? "0.00" : (v > 0 ? "+" : "") + F2(v);

    private static string? BuildRawHeadTelemetry(JsonObject? oc, bool isPrimary, bool detailed)
    {
        if (oc == null) return null;
        double pTop = JDouble(oc, "pwin_top", 0.5) * 100.0;
        double pAlt = JDouble(oc, "pwin_alt", 0.5) * 100.0;
        double dPwin = JDouble(oc, "d_pwin") * 100.0;
        double dVal = JDouble(oc, "d_val");
        double dFloors = JDouble(oc, "d_floors");
        double dCvarLow = JDouble(oc, "d_cvar_low");

        List<string> bits = new List<string>(4);
        bool showPwin = detailed ? (Math.Abs(dPwin) >= 0.05) : (isPrimary ? (dPwin >= 0.15) : (Math.Abs(dPwin) >= 0.15));
        if (showPwin && (detailed || Math.Round(pTop, 1) != Math.Round(pAlt, 1)))
        {
            string sign = dPwin >= 0 ? "+" : "";
            bits.Add(isPrimary
                ? $"P(win) {F1(pAlt)}%→{F1(pTop)}% ({sign}{F1(dPwin)}%p)"
                : $"P(win) {F1(pTop)}% ({sign}{F1(dPwin)}%p)");
        }
        if (detailed)
        {
            if (Math.Abs(dVal) >= 0.005)
            {
                bits.Add($"V {(dVal >= 0 ? "+" : "")}{dVal.ToString("0.000", CultureInfo.InvariantCulture)}");
            }
            if (Math.Abs(dFloors) >= 0.10)
            {
                bits.Add($"floors {(dFloors >= 0 ? "+" : "")}{F1(dFloors)}");
            }
            if (Math.Abs(dCvarLow) >= 0.005)
            {
                bits.Add($"CVaR20 {(dCvarLow >= 0 ? "+" : "")}{F2(dCvarLow)}");
            }
        }
        return bits.Count > 0 ? string.Join(" · ", bits) : null;
    }

    private static void BuildEntityTelemetry(
        JsonArray? factors,
        string rival,
        bool detailed,
        int maxItems,
        out string? directJoin,
        out string? penalizeJoin)
    {
        directJoin = null;
        penalizeJoin = null;
        if (factors == null || factors.Count == 0) return;

        List<string> directs = new List<string>(maxItems);
        List<string> pens = new List<string>(2);
        for (int i = 0; i < factors.Count; i++)
        {
            if (factors[i] is not JsonObject f) continue;
            string desc = DescribeEntityFactor(f);
            if (string.IsNullOrEmpty(desc)) continue;

            string role = (string?)f["role"] ?? "boosts_pick";
            double val = role == "penalizes_alt"
                ? JDouble(f, "rival_weight")
                : JDouble(f, "impact");
            string sign = val >= 0 ? "+" : "";
            string numStr = $"{sign}{(detailed ? F2(val) : F1(val))}";

            if (role == "penalizes_alt")
            {
                if (pens.Count < 2) pens.Add($"[{rival}] {numStr} ← {desc}");
            }
            else
            {
                if (directs.Count < maxItems) directs.Add($"{desc} {numStr}");
            }
        }
        if (directs.Count > 0) directJoin = string.Join(" · ", directs);
        if (pens.Count > 0) penalizeJoin = string.Join(" · ", pens);
    }

    private static string LocalizeBossEncounter(string key)
    {
        if (string.IsNullOrEmpty(key)) return "?";
        string? fromTable = LocalizeTableEntry("encounters", key + ".title");
        if (!string.IsNullOrEmpty(fromTable))
        {
            return fromTable!;
        }
        string fromEncModel = LocalizeModel("ENCOUNTER", key);
        if (!string.IsNullOrEmpty(fromEncModel) && !string.Equals(fromEncModel, key, StringComparison.OrdinalIgnoreCase))
        {
            return fromEncModel;
        }
        string stripped = key.EndsWith("_BOSS", StringComparison.Ordinal) ? key.Substring(0, key.Length - 5) : key;
        string mName = LocalizeModel("MONSTER", stripped);
        return !string.IsNullOrEmpty(mName) ? mName : stripped;
    }

    private static string EnemyLabel() => S(
        "Enemy", "敌方", "敵方", "적",
        "敵", "Gegner", "Ennemi", "Enemigo",
        "Inimigo", "Враг", "Wróg", "Nemico",
        "Düşman", "ศัตรู", "Musuh", "العدو");

    private static string SelfLabel() => S(
        "Self", "自身", "自身", "내",
        "自分", "Selbst", "Soi", "Propio",
        "Próprio", "Своё", "Własne", "Sé",
        "Kendi", "ตัวเอง", "Diri", "الذات");

    private static string DescribeEntityFactor(JsonObject f)
    {
        string fkind = (string?)f["kind"] ?? "";
        string key = (string?)f["key"] ?? "";
        switch (fkind)
        {
            case "boss":
            {
                string bName = LocalizeBossEncounter(key);
                string tag = S("Boss", "首领", "首領", "보스", "ボス", "Boss", "Boss", "Jefe", "Chefe", "Босс", "Boss", "Boss", "Boss", "บอส", "Bos", "الزعيم");
                return $"{tag} [{bName}]";
            }
            case "hp":
            {
                int curHp = JInt(f, "hp");
                int maxHp = JInt(f, "max_hp");
                string ratio = maxHp > 0 ? $"{curHp}/{maxHp}" : key;
                string tag = S("HP", "生命", "生命", "체력", "HP", "TP", "PV", "PV", "PV", "ОЗ", "PW", "PS", "CP", "HP", "HP", "الصحة");
                return $"{tag} [{ratio}]";
            }
            case "intent":
            {
                string mName = LocalizeModel("MONSTER", key);
                int dmg = JInt(f, "dmg");
                int hits = JInt(f, "hits");
                string foeTag = EnemyLabel();
                if (dmg > 0)
                {
                    string atk = hits > 1 ? $"{dmg}×{hits}" : $"{dmg}";
                    return Current == UiLang.En ? $"{mName} {atk}" : $"{foeTag}({mName}) {atk}";
                }
                return Current == UiLang.En ? mName : $"{foeTag}({mName})";
            }
            case "power":
            {
                bool isPlayer = f["is_player"]?.GetValue<bool>() != false;
                int amt = JInt(f, "amount");
                string pName = LocalizeModel("POWER", key);
                string amtStr = amt != 0 ? $" {amt}" : "";
                string side = isPlayer ? SelfLabel() : EnemyLabel();
                return $"{side} [{pName}{amtStr}]";
            }
            case "relic":
            {
                string rName = LocalizeModel("RELIC", key) + FormatCounter(f);
                string tag = S("Relic", "遗物", "遺物", "유물", "レリック", "Relikt", "Relique", "Reliquia", "Relíquia", "Реликвия", "Relikt", "Reliquia", "Kalıntı", "เรลิก", "Relik", "أثر");
                return $"{tag} [{rName}]";
            }
            case "potion":
            {
                string pName = LocalizeModel("POTION", key) + FormatCount(f);
                string tag = S("Potion", "药水", "藥水", "포션", "ポーション", "Trank", "Potion", "Poción", "Poção", "Зелье", "Mikstura", "Pozione", "İksir", "โพชั่น", "Ramuan", "جرعة");
                return $"{tag} [{pName}]";
            }
            case "orb":
            {
                string oName = LocalizeModel("ORB", key) + FormatCount(f);
                string tag = S("Orb", "充能球", "充能球", "구체", "オーブ", "Sphäre", "Orbe", "Orbe", "Orbe", "Сфера", "Kula", "Globo", "Küre", "ออร์บ", "Orb", "كرة");
                return $"{tag} [{oName}]";
            }
            case "hand_card":
            {
                string cName = FormatCardFactor(f, key);
                string tag = S("Hand", "手牌", "手牌", "손패", "手札", "Hand", "Main", "Mano", "Mão", "Рука", "Ręka", "Mano", "El", "มือ", "Tangan", "اليد");
                return $"{tag} [{cName}]";
            }
            case "pile_card":
            {
                string cName = FormatCardFactor(f, key);
                string tag = S("Pile", "牌堆", "牌堆", "더미", "山札/捨札", "Stapel", "Pile", "Pila", "Pilha", "Стопка", "Stos", "Pila", "Yığın", "กองการ์ด", "Tumpukan", "الكومة");
                return $"{tag} [{cName}]";
            }
            case "deck_card":
            {
                string cName = FormatCardFactor(f, key);
                string tag = S("Deck", "牌组", "牌組", "덱", "デッキ", "Deck", "Deck", "Mazo", "Deck", "Колода", "Talia", "Mazzo", "Deste", "เด็ค", "Dek", "المجموعة");
                return $"{tag} [{cName}]";
            }
            default:
                return key;
        }
    }

    private static int JInt(JsonObject o, string key, int fallback = 0) =>
        o[key] is JsonValue v && v.TryGetValue(out int x) ? x : fallback;

    private static double JDouble(JsonObject o, string key, double fallback = 0.0) =>
        o[key] is JsonValue v && (v.TryGetValue(out double d) ? true : (v.TryGetValue(out int i) && (d = i) == i))
            ? d
            : fallback;

    private static double? JDoubleOpt(JsonObject o, string key) =>
        o[key] is JsonValue v && (v.TryGetValue(out double d) ? true : (v.TryGetValue(out int i) && (d = i) == i))
            ? d
            : null;

    private static string FormatCardFactor(JsonObject f, string cardKey)
    {
        string cName = LocalizeModel("CARD", cardKey);
        bool upg = f["upgraded"]?.GetValue<bool>() == true;
        if (upg && !cName.EndsWith("+", StringComparison.Ordinal))
        {
            cName += "+";
        }
        return cName + FormatCount(f);
    }

    private static string FormatCount(JsonObject f)
    {
        int cnt = f["count"] is JsonValue cv && cv.TryGetValue(out int c) ? c : 1;
        return cnt > 1 ? $"×{cnt}" : "";
    }

    private static string FormatCounter(JsonObject f)
    {
        int cnt = f["counter"] is JsonValue cv && cv.TryGetValue(out int c) ? c : 0;
        return cnt > 0 ? $"({cnt})" : "";
    }
}
