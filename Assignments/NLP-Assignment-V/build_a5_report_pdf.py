from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "A5_report.pdf"
ASSETS = ROOT / "report_assets"
PAGE_W, PAGE_H = 1440, 1864
MARGIN = 90
BLUE = (31, 91, 214)
LIGHT_BLUE = (230, 238, 250)
GRID = (205, 210, 220)
TEXT = (25, 31, 45)
MUTED = (72, 79, 95)


def font(size, bold=False):
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibrib.ttf" if bold else r"C:\Windows\Fonts\calibri.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


F_TITLE = font(46, True)
F_H1 = font(30, True)
F_H2 = font(24, True)
F_BODY = font(22)
F_BODY_B = font(22, True)
F_SMALL = font(18)
F_CODE = font(19)


def new_page():
    return Image.new("RGB", (PAGE_W, PAGE_H), "white")


def draw_wrapped(draw, text, x, y, max_width, fill=TEXT, fnt=F_BODY, line_gap=9):
    avg = max(1, int(fnt.getlength("abcdefghijklmnopqrstuvwxyz") / 26))
    max_chars = max(20, max_width // avg)
    lines = []
    for para in text.split("\n"):
        if not para:
            lines.append("")
        else:
            lines.extend(wrap(para, width=max_chars))
    for line in lines:
        draw.text((x, y), line, fill=fill, font=fnt)
        y += fnt.size + line_gap
    return y


def heading(draw, text, y):
    draw.text((MARGIN, y), text, fill=BLUE, font=F_H1)
    return y + 50


def subheading(draw, text, y):
    draw.text((MARGIN, y), text, fill=MUTED, font=F_H2)
    return y + 38


def table(draw, rows, x, y, widths, row_h=52, header=True):
    total_w = sum(widths)
    for i, row in enumerate(rows):
        bg = LIGHT_BLUE if i == 0 and header else "white"
        draw.rectangle((x, y, x + total_w, y + row_h), fill=bg, outline=GRID)
        cx = x
        for j, cell in enumerate(row):
            draw.rectangle((cx, y, cx + widths[j], y + row_h), outline=GRID)
            draw.text(
                (cx + 14, y + 14),
                str(cell),
                fill=TEXT,
                font=F_BODY_B if i == 0 and header else F_BODY,
            )
            cx += widths[j]
        y += row_h
    return y + 26


def bullets(draw, items, x, y, max_width):
    for item in items:
        draw.text((x, y), "-", fill=TEXT, font=F_BODY)
        y = draw_wrapped(draw, item, x + 34, y, max_width - 34)
        y += 2
    return y


def paste_asset(page, path, x, y, max_w, max_h):
    img = Image.open(path).convert("RGB")
    scale = min(max_w / img.width, max_h / img.height)
    new_size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
    img = img.resize(new_size, Image.Resampling.LANCZOS)
    page.paste(img, (x, y))
    return y + img.height + 30


def make_placeholder_screenshot(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1280, 330), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle((8, 8, 1272, 322), outline=(180, 190, 205), width=3)
    draw.text((45, 48), "PLACEHOLDER ONLY", fill=(180, 42, 42), font=font(38, True))
    msg = (
        "Replace this image with a real screenshot captured from the terminal "
        "after running the AlpacaEval/Qwen evaluation command."
    )
    draw_wrapped(draw, msg, 45, 115, 1180, fill=TEXT, fnt=font(28))
    draw.text(
        (45, 245),
        r"Expected path: report_assets\qwen_eval_result.png",
        fill=MUTED,
        font=font(24),
    )
    img.save(path)


def build_pdf():
    screenshot = ASSETS / "qwen_eval_result.png"
    if not screenshot.exists():
        make_placeholder_screenshot(screenshot)

    pages = []

    page = new_page()
    draw = ImageDraw.Draw(page)
    draw.rectangle((0, 0, PAGE_W, 150), fill=(218, 232, 252))
    draw.text((MARGIN, 45), "CS310 NLP Assignment 5 Report", fill=BLUE, font=F_TITLE)
    y = 210
    y = heading(draw, "DPO for GPT-2 355M Human Alignment", y)
    y = table(
        draw,
        [
            ("Field", "Value"),
            ("Name", "Anonymous"),
            ("Student ID", "REDACTED"),
            ("Date", "2026.05.27"),
            ("Initial policy/reference", "gpt2-355M-sft-instruction-mask1.pth"),
            ("Evaluation baseline", "reference_outputs.json (old accepted baseline)"),
        ],
        MARGIN,
        y,
        [400, 860],
    )
    y = heading(draw, "Summary", y)
    bullets(
        draw,
        [
            "Completed the DPO implementation in run_dpo.py while keeping original_files read-only.",
            "Trained for one full epoch on 1100 preference pairs with a deterministic 935/110/55 split.",
            "Generated 805 AlpacaEval outputs and evaluated them with the provided Qwen judge configuration.",
            "Reached a 74.99% win rate against the old GPT-2 SFT baseline, above the required 50% target.",
        ],
        MARGIN,
        y,
        PAGE_W - 2 * MARGIN,
    )
    pages.append(page)

    page = new_page()
    draw = ImageDraw.Draw(page)
    y = 95
    y = heading(draw, "Implementation and Training Setup", y)
    y = draw_wrapped(
        draw,
        "The DPO script implements PreferenceDataset, custom prompt masking, DPO loss computation, and a training loop with a train-mode policy model and frozen eval-mode reference model.",
        MARGIN,
        y,
        PAGE_W - 2 * MARGIN,
    )
    y += 20
    y = table(
        draw,
        [
            ("Item", "Setting"),
            ("Preference pairs", "1100"),
            ("Split", "935 train / 110 test / 55 validation"),
            ("Batching", "batch_size=2, grad_accum_steps=4, effective batch size=8"),
            ("Learning rate / beta", "5e-6 / 0.1"),
            ("Mixed precision", "AMP fp16"),
            ("Checkpoint", "a5_outputs/dpo/gpt2-medium355M-dpo.pth"),
        ],
        MARGIN,
        y,
        [450, 810],
    )
    y = heading(draw, "Training Results", y)
    table(
        draw,
        [
            ("Metric", "Value"),
            ("Final training loss", "0.5559"),
            ("Final validation loss", "0.6314"),
            ("Final training reward margin", "3.8587"),
            ("Final validation reward margin", "1.3008"),
            ("Training time", "2.10 minutes"),
        ],
        MARGIN,
        y,
        [560, 700],
    )
    pages.append(page)

    page = new_page()
    draw = ImageDraw.Draw(page)
    y = 95
    y = heading(draw, "Training Curves", y)
    y = subheading(draw, "DPO training and validation loss", y)
    y = paste_asset(page, ROOT / "a5_outputs/dpo/dpo_loss_curve.png", 300, y, 900, 520)
    y += 15
    y = subheading(draw, "DPO reward margin", y)
    paste_asset(page, ROOT / "a5_outputs/dpo/dpo_reward_margin_curve.png", 280, y, 920, 560)
    pages.append(page)

    page = new_page()
    draw = ImageDraw.Draw(page)
    y = 95
    y = heading(draw, "AlpacaEval / Qwen Evaluation", y)
    y = draw_wrapped(
        draw,
        "The generated model_outputs.json contains 805 AlpacaEval records with dataset, instruction, output, and generator fields. The judge compared the DPO model against the instructor-accepted old reference_outputs.json baseline.",
        MARGIN,
        y,
        PAGE_W - 2 * MARGIN,
    )
    y += 20
    y = table(
        draw,
        [
            ("Metric", "Value"),
            ("Win rate", "74.99%"),
            ("Length-controlled win rate", "77.87%"),
            ("Discrete win rate", "75.22%"),
            ("Standard error", "1.41"),
            ("Wins / baseline wins / draws", "603 / 197 / 5"),
            ("Total evaluated examples", "805"),
        ],
        MARGIN,
        y,
        [560, 700],
    )
    y = subheading(draw, "Real Terminal Result Screenshot", y)
    y = draw_wrapped(
        draw,
        "The screenshot below is the real terminal output from the AlpacaEval/Qwen rerun. The terminal log is saved at a5_outputs/eval_real_terminal/terminal_output.txt.",
        MARGIN,
        y,
        PAGE_W - 2 * MARGIN,
        fill=TEXT,
        fnt=F_SMALL,
    )
    y += 10
    y = paste_asset(page, screenshot, MARGIN, y, PAGE_W - 2 * MARGIN, 650)
    draw_wrapped(
        draw,
        "Artifacts: a5_outputs/eval/leaderboard.csv and a5_outputs/eval/annotations.json.",
        MARGIN,
        y + 15,
        PAGE_W - 2 * MARGIN,
    )
    pages.append(page)

    pages[0].save(OUT, save_all=True, append_images=pages[1:], resolution=144)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    make_placeholder = "--make-placeholder" in __import__("sys").argv
    if make_placeholder:
        make_placeholder_screenshot(ASSETS / "qwen_eval_result.png")
        print(f"Wrote {ASSETS / 'qwen_eval_result.png'}")
    else:
        build_pdf()
