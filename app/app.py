"""Local demo app for the Papiamento toolkit: Search, Translate, Topic, Sentiment, Analyse article, Spelling, Words.

    .venv/bin/python app/app.py                  # http://127.0.0.1:7860
    .venv/bin/python app/app.py --port 7861 --share

Model paths come from TRANSLATOR_PATH / TOPIC_PATH / SENTIMENT_MODEL (see nmt/pipeline.py).
Models load once at start-up, on the GPU (bf16) when enough memory is free, else on the CPU.
"""
import argparse
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "nmt"))
from pipeline import PapiamentoToolkit  # noqa: E402

from feedback import COLUMNS, export_csv, log_event, recent_rows  # noqa: E402

# Real Aruban news sentences (24ora.com titles and opening lines) for the example buttons.
TRANSLATE_EXAMPLES = [
    ["Minister Geoffrey Wever: A informa parlamento cu economia a crece y inflacion lo sigui baha den 2024", "Papiamento → English"],
    ["DVG: No tin alerta na Aruba pa brote di Dengue", "Papiamento → English"],
    ["Aruba fuertemente representa durante feria prestigioso turistico di ITB Berlin 2024", "Papiamento → English"],
    ["The new hospital is a blessing for our community.", "English → Papiamento"],
]
TOPIC_EXAMPLES = [
    ["Tin un chauffeur burachi di menos riba caya. Diasabra atardi polis a para un auto marca Toyota na altura di Rooi Bosal na Santa Cruz."],
    ["Minister Dangui Oduber: Apertura di Plaza Comercio destina pa recrea y revitalisa Oranjestad bek"],
    ["Un anochi di nostalgia: Di tres edicion di Honor to Connor. Aruba ta den celebracion di 70 aña di Carnaval."],
    ["Resultado Lotto merdia pa dia 07 di Januari 2024"],
]
SENTIMENT_EXAMPLES = [
    ["Archie Rasmijn gradici na Aruba: Nan ta gradicido pa tur e ayudo ricibi."],
    ["Ladron adicto ta activo tur dia den Playa"],
    ["Darlaine Guedez-Erasmus (MEP): Wega Ariba Wiel ta un bunita iniciativa pa dun'e hoben tempo liber sano"],
    ["DVG: No tin alerta na Aruba pa brote di Dengue"],
]
ARTICLE_EXAMPLES = [
    ["Bushiri por poco a keda sin speeltuin. Diamars atardi alrededor di 6:20 pm brandweer a presenta cu urgencia den e compleho di casnan social na Bushiri p'un candela."],
    ["Dia Mundial di Yerba di Lama: Proteccion di e ecosistema crucial aki ta esencial. Dia 1 di Maart nos ta celebra Dia Mundial di Yerba di Lama, un dia dedica na conscientisacion di e importancia di yerba di lama y e necesidad pa conserva nan."],
    ["Minister Geoffrey Wever: A informa parlamento cu economia a crece y inflacion lo sigui baha den 2024. Riba 11 di januari 2024 Minister Geoffrey Wever a duna Parlamento di Aruba un update di e Economic Outlook."],
]

SEARCH_EXAMPLES = [
    ["aplica pa beca di estudio"],
    ["how do I apply for a study grant"],
    ["historia di Aruba"],
    ["Dia di Himno y Bandera"],
]
SPELLING_EXAMPLES = [
    ["E komunikashon di e gobièrnu ku e pueblo ta importante i nos ta kontentu ku e kambio."],
    ["E muchanan ta bai skol kada dia."],
    ["Mutashon ta agregá variashon genétiko nobo, i selekshon ta kit'e for di e grupo."],
]
LOOKUP_EXAMPLES = [["school"], ["awa"], ["government"], ["contento"]]
SOURCES = {  # label -> search filters
    "All sources": {},
    "Government services (gobierno.aw)": {"source": "gobierno_aw"},
    "Government (incl. archives)": {"domain": "government"},
    "Culture": {"domain": "culture"},
    "Education": {"domain": "education"},
    "News": {"domain": "news"},
    "Religion": {"domain": "religion"},
}
SPELLINGS = {"Any spelling": None, "Aruban (aw)": "aw", "Curaçao/Bonaire (cw)": "cw"}

DIRECTIONS = {"Papiamento → English": ("pap", "eng"), "English → Papiamento": ("eng", "pap")}


def build(kit):
    topic_ready = kit.has_topic_model()
    no_topic = {"(topic model not trained yet: run nmt/train_classifier.py)": 1.0}

    def do_translate(text, direction, aruban):
        if not text.strip():
            return "", ""
        src, tgt = DIRECTIONS[direction]
        res = kit.translate(text, src, tgt, aruban_spelling=aruban, details=True)
        if not res["changes"]:
            return res["text"], ""
        words = ", ".join(f"`{c['from']}` → `{c['to']}`" for c in res["changes"])
        note = f"<details><summary>Aruban spelling: {len(res['changes'])} word(s) converted</summary>\n\n{words}\n\nConverted from: {res['raw']}\n</details>"
        return res["text"], note

    def do_topic(text):
        if not text.strip():
            return {}
        return kit.topic(text)["scores"] if topic_ready else no_topic

    def do_sentiment(text):
        if not text.strip():
            return {}, ""
        res = kit.sentiment(text)
        return res["scores"], res["english"]

    def do_article(text):
        if not text.strip():
            return {}, {}, ""
        topic = kit.topic(text)["scores"] if topic_ready else no_topic
        sent = kit.sentiment(text)
        return topic, sent["scores"], sent["english"]

    search_ready = kit.has_search_index()

    def do_search(query, source, spelling, k, translate):
        if not query.strip():
            return ""
        if not search_ready:
            return "_Search index not built yet: run `python nmt/search_index.py build`._"
        filters = dict(SOURCES[source], **({"orthography": SPELLINGS[spelling]} if SPELLINGS[spelling] else {}))
        groups = kit.search_grouped(query, k=int(k), filters=filters, translate_results=translate, k_archive=3)
        results, archive = groups["main"], groups["archive"]
        if not results and not archive:
            return "_No results._"
        first = (results or archive)[0]
        head = f"Query language: **{first['query_lang']}**"
        if first["keyword_query"] != query:
            head += f" · keyword search used the Papiamento translation: _{first['keyword_query']}_"

        def render(i, r):
            meta = " · ".join(x for x in (r["domain"], r["source"], r["orthography"], r["date"]) if x)
            title = r["title"] or r["url"]
            block = f"**{i}. [{title}]({r['url']})**  \n<small>{meta} · score {r['score']:.4f}</small>\n\n{r['snippet']}"
            if r.get("english"):
                block += f"\n\n> _English:_ {r['english']}"
            return block

        parts = [head] + [render(i, r) for i, r in enumerate(results, 1)]
        out = "\n\n---\n\n".join(parts)
        if archive:
            out += "\n\n### From the archives\n<small>Scanned newspapers, magazines and records on archive.org (OCR text, often decades old).</small>\n\n"
            out += "\n\n---\n\n".join(render(i, r) for i, r in enumerate(archive, 1))
        return out

    def do_spelling(text):
        if not text.strip():
            return "", ""
        res = kit.spelling(text)
        lines = [f"- `{c['from']}` → `{c['to']}` ({c['reason']})" for c in res["changes"]]
        lines += [f"- note: `{x['word']}`: prefer {', '.join(x['use'])} ({x['reason']})" for x in res["suggestions"]]
        return res["text"], "\n".join(lines) or "_No changes: the text already looks Aruban._"

    def do_lookup(word):
        rows = kit.lookup(word)
        return [[r["english"], r["papiamento"], r["match"]] for r in rows]

    info = kit.describe()
    models = {"pap2eng": info["translator_pap2eng"], "eng2pap": info["translator_eng2pap"]}

    def as_text(value):
        """Flatten a component value (text, markdown, dataframe) for the feedback log."""
        if hasattr(value, "to_dict"):  # pandas DataFrame from gr.Dataframe
            return "; ".join(" = ".join(str(v) for v in row[:2]) for row in value.values.tolist())
        if isinstance(value, dict) and "data" in value:
            return "; ".join(" = ".join(str(v) for v in row[:2]) for row in value["data"])
        return "" if value is None else str(value)

    def feedback_block(tab, inputs, output, direction=None):
        """👍 / 👎 / Correct it under a tab; every click appends one event to data/feedback/feedback.jsonl."""
        comps = inputs + [output] + ([direction] if direction is not None else [])

        def record(rating, vals, correction="", note=""):
            vals = list(vals)
            extra = {"direction": vals.pop()} if direction is not None else {}
            out = vals.pop()
            inp = " | ".join(as_text(v) for v in vals)
            if not inp.strip():
                return "_Nothing to rate yet._"
            log_event(tab, inp, as_text(out), rating, models, correction, note, **extra)
            return {"up": "Thanks, saved 👍", "down": "Thanks, saved 👎"}.get(rating, "Correction saved. Danki!")

        with gr.Row():
            up = gr.Button("👍", size="sm", scale=0, min_width=60)
            down = gr.Button("👎", size="sm", scale=0, min_width=60)
            status = gr.Markdown()
        with gr.Accordion("Correct it", open=False):
            corr = gr.Textbox(label="Correct Aruban text", lines=2)
            note = gr.Textbox(label="Note (optional)", lines=1)
            send = gr.Button("Save correction", size="sm")
        up.click(lambda *v: record("up", v), comps, status, api_name=f"rate_up_{tab.lower()}")
        down.click(lambda *v: record("down", v), comps, status, api_name=f"rate_down_{tab.lower()}")

        def save(*v):
            *vals, c, n = v
            if not c.strip() and not n.strip():
                return "_Type the correct text or a note first._", c, n
            return record("correction", vals, c, n), "", ""

        send.click(save, comps + [corr, note], [status, corr, note], api_name=f"feedback_{tab.lower()}")
    with gr.Blocks(title="Papiamento toolkit") as demo:
        gr.Markdown(
            "# Papiamento toolkit (MVP)\n"
            f"Translator pap→eng: `{info['translator_pap2eng']}` · eng→pap: `{info['translator_eng2pap']}`"
            f"{' (' + info['translator_note'] + ')' if info['translator_note'] else ''} · Topic: `{info['topic'] or 'not trained yet'}` · "
            f"Sentiment: `{info['sentiment']}` via pap→eng translation · Search index: `{info['search_index'] or 'not built yet'}` · "
            f"Device: `{info['device']}` ({info['dtype']})"
        )
        with gr.Tab("Search"):
            q_in = gr.Textbox(label="Search government, culture and news information (English or Papiamento)")
            with gr.Row():
                q_src = gr.Dropdown(list(SOURCES), value="All sources", label="Source")
                q_spell = gr.Dropdown(list(SPELLINGS), value="Any spelling", label="Spelling")
                q_k = gr.Slider(1, 20, value=5, step=1, label="Results")
                q_tr = gr.Checkbox(label="Translate results to English", value=False)
            q_btn = gr.Button("Search", variant="primary")
            q_out = gr.Markdown()
            q_btn.click(do_search, [q_in, q_src, q_spell, q_k, q_tr], q_out, api_name="search")
            q_in.submit(do_search, [q_in, q_src, q_spell, q_k, q_tr], q_out)
            gr.Examples(SEARCH_EXAMPLES, q_in)
            feedback_block("Search", [q_in], q_out)
        with gr.Tab("Translate"):
            t_in = gr.Textbox(label="Text", lines=5)
            with gr.Row():
                t_dir = gr.Radio(list(DIRECTIONS), value="Papiamento → English", label="Direction")
                t_aw = gr.Checkbox(value=True, label="Aruban spelling (AB 2018) for Papiamento output")
            t_btn = gr.Button("Translate", variant="primary")
            t_out = gr.Textbox(label="Translation", lines=5)
            t_note = gr.Markdown()
            t_btn.click(do_translate, [t_in, t_dir, t_aw], [t_out, t_note], api_name="translate")
            gr.Examples(TRANSLATE_EXAMPLES, [t_in, t_dir])
            feedback_block("Translate", [t_in], t_out, direction=t_dir)
        with gr.Tab("Topic"):
            c_in = gr.Textbox(label="Papiamento news text (title and/or body)", lines=6)
            c_btn = gr.Button("Categorise", variant="primary")
            c_out = gr.Label(label="Topic", num_top_classes=5)
            c_btn.click(do_topic, c_in, c_out, api_name="topic")
            gr.Examples(TOPIC_EXAMPLES, c_in)
        with gr.Tab("Sentiment"):
            s_in = gr.Textbox(label="Papiamento text", lines=4)
            s_btn = gr.Button("Analyse sentiment", variant="primary")
            s_out = gr.Label(label="Sentiment")
            s_eng = gr.Textbox(label="English translation used for classification", lines=3)
            s_btn.click(do_sentiment, s_in, [s_out, s_eng], api_name="sentiment")
            gr.Examples(SENTIMENT_EXAMPLES, s_in)
            gr.Markdown("_MVP: the text is machine-translated to English and scored by an English model._")
        with gr.Tab("Analyse article"):
            a_in = gr.Textbox(label="Paste a Papiamento article", lines=10)
            a_btn = gr.Button("Analyse", variant="primary")
            with gr.Row():
                a_topic = gr.Label(label="Topic", num_top_classes=5)
                a_sent = gr.Label(label="Sentiment")
            a_eng = gr.Textbox(label="English translation", lines=8)
            a_btn.click(do_article, a_in, [a_topic, a_sent, a_eng], api_name="analyse")
            gr.Examples(ARTICLE_EXAMPLES, a_in)
        with gr.Tab("Spelling"):
            sp_in = gr.Textbox(label="Papiamento in Curaçao/Bonaire spelling", lines=4)
            sp_btn = gr.Button("Convert to Aruban spelling", variant="primary")
            sp_out = gr.Textbox(label="Aruban spelling", lines=4)
            sp_changes = gr.Markdown()
            sp_btn.click(do_spelling, sp_in, [sp_out, sp_changes], api_name="spelling")
            gr.Examples(SPELLING_EXAMPLES, sp_in)
            feedback_block("Spelling", [sp_in], sp_out)
            gr.Markdown("_Word list and variants: ARUBAGOV33/papiamento (Papiamento Open Data contributors, CC BY 4.0). "
                        "Words not in the variant list are converted only when the result is in the AB 2018 word list._")
        with gr.Tab("Words"):
            w_in = gr.Textbox(label="English or Papiamento word")
            w_btn = gr.Button("Look up", variant="primary")
            w_out = gr.Dataframe(headers=["English", "Papiamento", "Match"], interactive=False)
            w_btn.click(do_lookup, w_in, w_out, api_name="lookup")
            w_in.submit(do_lookup, w_in, w_out)
            gr.Examples(LOOKUP_EXAMPLES, w_in)
            feedback_block("Words", [w_in], w_out)
            gr.Markdown("_ARUBAGOV33 lexicon (CC BY 4.0). Most English glosses are machine drafts._")
        with gr.Tab("Feedback"):
            gr.Markdown("Recent ratings and corrections (newest first), stored in `data/feedback/feedback.jsonl`.")
            f_refresh = gr.Button("Refresh", size="sm")
            f_table = gr.Dataframe(headers=COLUMNS, value=lambda: recent_rows(50), interactive=False, wrap=True)
            f_export = gr.Button("Export CSV", size="sm")
            f_file = gr.File(label="CSV export")
            f_refresh.click(lambda: recent_rows(50), None, f_table, api_name="feedback_recent")
            f_export.click(export_csv, None, f_file, api_name="feedback_export")
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="create a public gradio.live link (off by default)")
    p.add_argument("--device", help="cuda or cpu (default: GPU if enough memory is free)")
    args = p.parse_args()

    kit = PapiamentoToolkit(device=args.device).load_all()
    print(f"Loaded: {kit.describe()}", flush=True)
    build(kit).queue().launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
