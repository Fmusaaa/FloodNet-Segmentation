"""Penulis .docx berbasis template AICT tanpa pustaka tambahan (zipfile + XML teks).

Template dipakai apa adanya (gaya, kop jurnal, header/footer, ukuran halaman). Halaman panduan tata letak dan
isi contoh dibuang; badan dokumen diisi ulang dengan paragraf bergaya ``*-AICT``. Gambar ditambahkan ke
``word/media`` beserta relasinya.
"""

from __future__ import annotations

import html
import re
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from floodnet_seg.paper.manuscript import Run, italicise

EMU_PER_MM = 36000
TWIPS_PER_MM = 56.6929
TEXT_WIDTH_MM = 170.0  # A4 210 mm - margin kiri/kanan 20 mm (template)
JOURNAL_MARK = "logo-name.png"  # paragraf kop jurnal pada template (awal bagian yang dipertahankan)
TITLE_STYLE = "Title-AICT"
RUNNING_TITLE_MARK = "[Replace with Running Title of Your Paper]"  # teks contoh di header template
# Baris kop yang baru terisi setelah naskah terbit (volume, ISSN, DOI): dibuang agar tidak ada placeholder tersisa.
MASTHEAD_PLACEHOLDERS = ("Vol. [X]", "Published Online [Month Year]")
SCRIPT = re.compile(r"([_^]\{[^{}]*\})")  # subskrip _{..} / superskrip ^{..}


@dataclass
class TableSpec:
    header: list[str]
    rows: list[list[str]]
    widths: list[float]                 # bobot relatif lebar kolom
    left_cols: tuple[int, ...] = (0,)   # kolom rata kiri (default)
    best_rows: tuple[int, ...] = ()     # indeks baris terbaik (disorot)
    note: str = ""


@dataclass
class DocxBuilder:
    template: Path
    header_fill: str
    best_fill: str
    best_color: str
    bw: dict[str, Any] | None = None   # varian hitam-putih (booktabs): color, outer_rule_size, header_rule_size
    parts: list[str] = field(default_factory=list)
    images: list[tuple[str, bytes]] = field(default_factory=list)
    keep_rows: int = 0                 # tabel dengan baris <= nilai ini dijaga utuh dalam satu halaman
    italic: re.Pattern[str] | None = None   # istilah asing yang dimiringkan di isi tabel (naskah Indonesia)

    # --- paragraf ------------------------------------------------------------------------------------------
    @staticmethod
    def _run(text: str, bold: bool = False, italic: bool = False, extra: str = "") -> str:
        """Satu run teks; ``_{..}`` / ``^{..}`` di dalam teks menjadi subskrip / superskrip."""
        out = []
        for piece in SCRIPT.split(text):
            if not piece:
                continue
            ext = extra
            if SCRIPT.fullmatch(piece):
                ext += f'<w:vertAlign w:val="{"subscript" if piece[0] == "_" else "superscript"}"/>'
                piece = piece[2:-1]
            props = ("<w:b/>" if bold else "") + ("<w:i/>" if italic else "") + ext
            rpr = f"<w:rPr>{props}</w:rPr>" if props else ""
            out.append(f'<w:r>{rpr}<w:t xml:space="preserve">{escape(piece)}</w:t></w:r>')
        return "".join(out)

    def paragraph(self, style: str, runs: list[Run] | str, prefix: list[str] | None = None, ppr_extra: str = "") -> None:
        if isinstance(runs, str):
            runs = [(runs, False, False)]
        body = "".join(prefix or []) + "".join(self._run(t, b, i) for t, b, i in runs if t)
        self.parts.append(f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{ppr_extra}</w:pPr>{body}</w:p>')

    def labelled(self, style: str, label: str, runs: list[Run], label_color: str = "1A3A6B") -> None:
        """Paragraf berawalan label tebal berwarna, mis. "Abstract: " / "Index Terms: "."""
        self.paragraph(style, runs, [self._run(label, True, extra=f'<w:color w:val="{label_color}"/>')])

    def authors(self, text: str) -> None:
        """``Nama^1,*^`` -> nama + superskrip (gaya template)."""
        out = []
        for i, piece in enumerate(re.split(r"\^([^^]*)\^", text)):
            if i % 2:
                out.append(self._run(piece, extra='<w:b w:val="0"/><w:color w:val="E87A1E"/><w:sz w:val="16"/>'
                                                  '<w:vertAlign w:val="superscript"/>'))
            elif piece:
                out.append(self._run(piece))
        self.parts.append(f'<w:p><w:pPr><w:pStyle w:val="Author-AICT"/></w:pPr>{"".join(out)}</w:p>')

    def caption(self, style: str, label: str, text: list[Run]) -> None:
        if style == "TableCaption-AICT":
            color = f'<w:color w:val="{self.bw["color"]}"/>' if self.bw else ""
            body = self._run(label, extra=color) + "".join(
                self._run(t, b, i, ('<w:b w:val="0"/>' if not b else "") + color) for t, b, i in text)
        else:
            body = self._run(label, True) + "".join(self._run(t, b, i) for t, b, i in text)
        keep = "<w:keepNext/>" if style == "TableCaption-AICT" else ""   # judul tabel tidak terpisah dari tabelnya
        self.parts.append(f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{keep}</w:pPr>{body}</w:p>')

    def reference(self, number: int, text: str) -> None:
        """Entri IEEE; bagian ``_miring_`` (nama jurnal/buku) dicetak miring."""
        runs = [self._run(f"[{number}]"), "<w:r><w:tab/></w:r>"]
        for i, piece in enumerate(re.split(r"(?<![\w/.])_([^_]+?)_(?!\w)", text)):
            if piece:
                runs.append(self._run(piece, italic=bool(i % 2)))
        self.parts.append(f'<w:p><w:pPr><w:pStyle w:val="Reference-AICT"/></w:pPr>{"".join(runs)}</w:p>')

    def equation(self, text: str) -> None:
        """Rumus satu baris (gaya Equation-AICT); subskrip/superskrip lewat ``_{..}`` / ``^{..}``."""
        self.parts.append(f'<w:p><w:pPr><w:pStyle w:val="Equation-AICT"/><w:keepNext/></w:pPr>{self._run(text)}</w:p>')

    # --- gambar --------------------------------------------------------------------------------------------
    def figure(self, png: Path, width_mm: float, max_height_mm: float | None = None) -> None:
        """Sisipkan gambar selebar ``width_mm``; bila lebih tinggi dari ``max_height_mm``, diperkecil proporsional
        agar gambar dan keterangannya muat dalam satu halaman."""
        data = png.read_bytes()
        w, h = struct.unpack(">II", data[16:24])
        if max_height_mm is not None and width_mm * h / w > max_height_mm:
            width_mm = max_height_mm * w / h
        cx = int(width_mm * EMU_PER_MM)
        cy = int(cx * h / w)
        self.images.append((f"fig{len(self.images) + 1}.png", data))
        rid, n = f"rIdFig{len(self.images)}", len(self.images)
        drawing = (
            f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:docPr id="{1000 + n}" name="Figure {n}"/><wp:cNvGraphicFramePr>'
            '<a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/>'
            '</wp:cNvGraphicFramePr><a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:nvPicPr><pic:cNvPr id="{n}" name="fig{n}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
            '</wp:inline></w:drawing>')
        self.parts.append('<w:p><w:pPr><w:pStyle w:val="Normal-AICT"/><w:keepNext/><w:spacing w:before="120" w:after="40"/>'
                          f'<w:jc w:val="center"/></w:pPr><w:r>{drawing}</w:r></w:p>')

    # --- tabel ---------------------------------------------------------------------------------------------
    def table(self, spec: TableSpec) -> None:
        start = len(self.parts)
        if self.bw:
            self._table_bw(spec)
        else:
            self._table_color(spec)
        if len(spec.rows) <= self.keep_rows:      # "keep with next" di semua baris kecuali yang terakhir
            head, sep, last = self.parts[start].rpartition("<w:tr>")
            self.parts[start] = re.sub(r'(<w:pStyle w:val="Table[^"]*"/>)', r"\1<w:keepNext/>", head) + sep + last
        # jarak kecil sesudah tabel agar teks berikutnya tidak menempel
        self.parts.append('<w:p><w:pPr><w:pStyle w:val="Normal-AICT"/><w:spacing w:before="0" w:after="0" w:line="120" '
                          'w:lineRule="exact"/></w:pPr></w:p>')

    def _table_color(self, spec: TableSpec) -> None:
        total = TEXT_WIDTH_MM * TWIPS_PER_MM
        widths = [int(total * w / sum(spec.widths)) for w in spec.widths]
        border = "".join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="{self.header_fill}"/>'
                         for s in ("top", "left", "bottom", "right"))

        def cell(text: str, width: int, style: str, fill: str | None, bold_color: str | None) -> str:
            shd = f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>' if fill else ""
            extra = f'<w:b/><w:color w:val="{bold_color}"/>' if bold_color else ""
            runs = "".join(self._run(t, b, i, extra) for t, b, i in italicise(_cell_runs(text), self.italic))
            return (f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/><w:tcBorders>{border}</w:tcBorders>{shd}'
                    f'</w:tcPr><w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr>{runs}</w:p></w:tc>')

        rows = ['<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>' +
                "".join(cell(h, widths[j], "TableHeader-AICT", self.header_fill, None) for j, h in enumerate(spec.header))
                + "</w:tr>"]
        for i, row in enumerate(spec.rows):
            best = i in spec.best_rows
            cells = []
            for j, text in enumerate(row):
                style = "TableContentLeft-AICT" if j in spec.left_cols else "TableContent-AICT"
                cells.append(cell(text, widths[j], style, self.best_fill if best else None,
                                  self.best_color if best else None))
            rows.append("<w:tr><w:trPr><w:cantSplit/></w:trPr>" + "".join(cells) + "</w:tr>")
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
        self.parts.append('<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="0" w:type="auto"/>'
                          '<w:jc w:val="center"/><w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" '
                          'w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr>'
                          f'<w:tblGrid>{grid}</w:tblGrid>{"".join(rows)}</w:tbl>')

    def _table_bw(self, spec: TableSpec) -> None:
        """Tabel hitam-putih gaya booktabs: tanpa warna latar dan garis tegak; garis tebal di atas & bawah tabel,
        garis tipis di bawah judul kolom. Baris terbaik hanya dicetak tebal."""
        assert self.bw is not None
        color, outer, mid = self.bw["color"], self.bw["outer_rule_size"], self.bw["header_rule_size"]
        total = TEXT_WIDTH_MM * TWIPS_PER_MM
        widths = [int(total * w / sum(spec.widths)) for w in spec.widths]

        def rule(side: str, size: int | None) -> str:
            if size is None:
                return f'<w:{side} w:val="nil"/>'
            return f'<w:{side} w:val="single" w:sz="{size}" w:space="0" w:color="{color}"/>'

        def cell(text: str, width: int, style: str, top: int | None, bottom: int | None, bold: bool) -> str:
            borders = rule("top", top) + rule("left", None) + rule("bottom", bottom) + rule("right", None)
            extra = (f'<w:b/><w:color w:val="{color}"/>' if bold else "")
            runs = "".join(self._run(t, b, i, extra) for t, b, i in italicise(_cell_runs(text), self.italic))
            return (f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/><w:tcBorders>{borders}</w:tcBorders>'
                    f'</w:tcPr><w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr>{runs}</w:p></w:tc>')

        rows = ['<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>' +
                "".join(cell(h, widths[j], "TableHeader-AICT", outer, mid, True) for j, h in enumerate(spec.header))
                + "</w:tr>"]
        last = len(spec.rows) - 1
        for i, row in enumerate(spec.rows):
            cells = [cell(text, widths[j], "TableContentLeft-AICT" if j in spec.left_cols else "TableContent-AICT",
                          None, outer if i == last else None, i in spec.best_rows) for j, text in enumerate(row)]
            rows.append("<w:tr><w:trPr><w:cantSplit/></w:trPr>" + "".join(cells) + "</w:tr>")
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
        nil = "".join(f'<w:{s} w:val="nil"/>' for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
        self.parts.append('<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/><w:jc w:val="center"/>'
                          f'<w:tblBorders>{nil}</w:tblBorders><w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" '
                          'w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr>'
                          f'<w:tblGrid>{grid}</w:tblGrid>{"".join(rows)}</w:tbl>')

    # --- simpan --------------------------------------------------------------------------------------------
    def save(self, out: Path, title: str, running_title: str = "") -> Path:
        with zipfile.ZipFile(self.template) as zin:
            files = {n: zin.read(n) for n in zin.namelist()}
        doc = files["word/document.xml"].decode("utf-8")
        body_start = doc.index("<w:body>") + len("<w:body>")
        body_end = doc.index("</w:body>")
        children = top_level_children(doc[body_start:body_end])
        keep_from = next(i for i, c in enumerate(children) if JOURNAL_MARK in c)
        keep_to = next(i for i, c in enumerate(children) if f'w:val="{TITLE_STYLE}"' in c)
        sect = next(c for c in children if c.startswith("<w:sectPr"))
        kept = [re.sub(r'<w:br w:type="page"/>|<w:lastRenderedPageBreak/>|<w:pageBreakBefore/>', "", c)
                for c in children[keep_from:keep_to]
                if not any(mark in "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", c)) for mark in MASTHEAD_PLACEHOLDERS)]
        new_body = "".join(kept) + "".join(self.parts) + sect
        doc = doc[:body_start] + new_body + doc[body_end:]
        files["word/document.xml"] = doc.encode("utf-8")
        rels = files["word/_rels/document.xml.rels"].decode("utf-8")
        img_type = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
        add = "".join(f'<Relationship Id="rIdFig{i + 1}" Type="{img_type}" Target="media/{name}"/>'
                      for i, (name, _) in enumerate(self.images))
        files["word/_rels/document.xml.rels"] = rels.replace("</Relationships>", add + "</Relationships>").encode("utf-8")
        for name, data in self.images:
            files[f"word/media/{name}"] = data
        ct = files["[Content_Types].xml"].decode("utf-8")
        if 'Extension="png"' not in ct:
            ct = ct.replace("<Default ", '<Default Extension="png" ContentType="image/png"/><Default ', 1)
        files["[Content_Types].xml"] = ct.encode("utf-8")
        for name in [n for n in files if n.startswith("word/header") and n.endswith(".xml")]:
            head = files[name].decode("utf-8")
            if RUNNING_TITLE_MARK in head:
                files[name] = head.replace(RUNNING_TITLE_MARK, escape(running_title or title)).encode("utf-8")
            elif "Replace with" in head:
                # placeholder terpotong di beberapa run: gabungkan isi run-run itu
                head = re.sub(r"\[?Replace with[^<]*", escape(running_title or title), head)
                files[name] = head.encode("utf-8")
        if "docProps/core.xml" in files:
            core = files["docProps/core.xml"].decode("utf-8")
            core = re.sub(r"<dc:title>.*?</dc:title>|<dc:title/>", f"<dc:title>{escape(title)}</dc:title>", core)
            # sisa metadata template (pembuat, deskripsi "generated by ...", pengubah terakhir) dikosongkan
            for tag in ("dc:creator", "dc:description", "cp:lastModifiedBy"):
                core = re.sub(rf"<{tag}>.*?</{tag}>|<{tag}/>", f"<{tag}></{tag}>", core)
            files["docProps/core.xml"] = core.encode("utf-8")
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
            for name, data in files.items():
                zout.writestr(name, data)
        return out


def _cell_runs(text: str) -> list[Run]:
    from floodnet_seg.paper.manuscript import inline_runs

    return inline_runs(text)


TAG = re.compile(r"<(/?)([A-Za-z][\w:.-]*)[^>]*?(/?)>")


def top_level_children(xml: str) -> list[str]:
    """Potong isi ``<w:body>`` menjadi elemen anak tingkat atas (w:p, w:tbl, w:sectPr, ...)."""
    out, depth, start = [], 0, None
    for m in TAG.finditer(xml):
        closing, selfclose = m.group(1) == "/", m.group(3) == "/" or m.group(0).endswith("/>")
        if depth == 0 and not closing:
            start = m.start()
            if selfclose:
                out.append(m.group(0))
                continue
        if closing:
            depth -= 1
            if depth == 0 and start is not None:
                out.append(xml[start:m.end()])
                start = None
        elif not selfclose:
            depth += 1
    return out


def docx_text(path: Path) -> str:
    """Teks polos seluruh paragraf docx (untuk cek & tes)."""
    with zipfile.ZipFile(path) as z:
        doc = z.read("word/document.xml").decode("utf-8")
    paras = re.findall(r"<w:p[ >].*?</w:p>", doc, re.S)
    return "\n".join(html.unescape("".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", p))) for p in paras)
