"""PDF 业务层：唯一允许持有 fitz.Document 的地方（且只在 GUI 主线程访问）。

后台渲染需要的数据通过 :meth:`PdfDocument.render_source` 取快照：
- 未修改文档 → 直接给文件路径 + 密码；
- 已修改文档 → 把当前内容另存一份临时副本，把副本路径交给后台
  （比 ``tobytes()`` 内存快照快约 8 倍，且后台能缓存句柄）。

同时负责破坏性修改的安全保存：先写同目录临时文件，成功后原子替换，
替换前先关闭当前文档（Windows 下打开的文件无法被替换）。
"""

from __future__ import annotations

import atexit
import itertools
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from PySide6.QtCore import QObject, Signal

from .errors import (
    PdfAccessError,
    PdfCorruptError,
    PdfPasswordInvalid,
    PdfPasswordRequired,
    PdfToolError,
    ensure_free_space,
    ensure_writable_dir,
)
from .fitz_backend import fitz
from .renderer import RenderSource, release_all_documents

A4_WIDTH_PT = 595.0
A4_HEIGHT_PT = 842.0

# 渲染副本（临时文件）的本进程台账：进程退出时兜底清理，防止残留
_RENDER_TEMP_FILES: set[str] = set()
# 实例序号：同一个进程里可能有多个文档（主窗口 + 幻灯片…），
# 只用 token/version 命名会撞车，互相覆盖内容
_INSTANCE_SEQ = itertools.count(1)


def _sweep_temp_files() -> None:
    for name in list(_RENDER_TEMP_FILES):
        try:
            os.unlink(name)
        except OSError:
            pass
        else:
            _RENDER_TEMP_FILES.discard(name)


atexit.register(_sweep_temp_files)


def _has_embedded_fonts(doc) -> bool:
    """文档里是否真有嵌入的字体文件。

    ``subset_fonts()`` 对没有嵌入字体的文档（用内置 Helvetica 之类）纯属白跑，
    实测每次要 16~68ms；而扫描字体表本身只要 0.06ms/页。
    ``get_page_fonts`` 返回项的第 2 个字段是字体文件扩展名：内置字体是 ``n/a``，
    嵌入字体是 ``ttf``/``otf``/``cff`` 等 —— 这就是判定依据。
    漏判的代价只是输出文件略大，不会影响内容正确性。
    """
    try:
        pages = min(doc.page_count, FONT_PROBE_PAGES)
    except Exception:
        return True  # 判断不了就按"有"处理，走更保守的老路
    for index in range(pages):
        try:
            entries = doc.get_page_fonts(index, full=False)
        except Exception:
            continue
        for entry in entries:
            if len(entry) < 2:
                continue
            ext = str(entry[1]).strip().lower()
            if ext and ext not in ("n/a", "none", "builtin"):
                return True
    return False


# 字体探测扫描的页数：字体通常集中在前几页，扫太多页收益递减
FONT_PROBE_PAGES = 12

# 保存时的垃圾回收级别。实测 150 页文档（含批注）：
#   garbage=3 → 587ms，garbage=2 → 13ms，输出体积完全相同（965KB）。
# 差别在于 3 会额外做一次全局"未引用对象"清理，对本工具产出的文档没有收益。
SAVE_GARBAGE_LEVEL = 2
SAVE_DEFLATE = True


@dataclass
class DocumentInfo:
    path: Optional[Path]
    title: str = ""
    author: str = ""
    subject: str = ""
    keyword: str = ""
    creator: str = ""
    producer: str = ""
    created: str = ""
    page_count: int = 0
    encrypted: bool = False
    file_size: int = 0
    version: str = ""


class PdfDocument(QObject):
    """对 fitz.Document 的封装 + 修改状态管理。"""

    opened = Signal()
    closed = Signal()
    reset = Signal()             # 页数 / 顺序变化
    content_changed = Signal()   # 内容变化（旋转、批注、元信息）
    page_content_changed = Signal(int)  # 单页内容变化（批注），用于局部重绘
    modified_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._doc: Optional["fitz.Document"] = None
        self._path: Optional[Path] = None
        self._password: Optional[str] = None
        self._encrypted = False
        self._modified = False
        self._token = 0          # 文档会话标识：每次打开 +1
        self._version = 0        # 内容版本：每次修改 +1
        self._snapshot: Optional[bytes] = None
        self._snapshot_version = -1
        # 已修改文档的渲染副本（临时文件）与它对应的版本
        self._render_copy: Optional[Path] = None
        self._render_copy_version = -1
        self._render_copies: list[Path] = []
        self._instance = next(_INSTANCE_SEQ)
        self._page_sizes: list[tuple[float, float]] = []
        self._page_rotations: dict[int, int] = {}

    # ================= 基础信息 =================

    @property
    def is_open(self) -> bool:
        return self._doc is not None

    @property
    def path(self) -> Optional[Path]:
        return self._path

    @property
    def password(self) -> Optional[str]:
        return self._password

    @property
    def token(self) -> int:
        return self._token

    @property
    def version(self) -> int:
        return self._version

    @property
    def modified(self) -> bool:
        return self._modified

    @property
    def page_count(self) -> int:
        return self._doc.page_count if self._doc is not None else 0

    @property
    def is_encrypted(self) -> bool:
        return self._encrypted

    @property
    def file_size(self) -> int:
        if self._path is None:
            return 0
        try:
            return self._path.stat().st_size
        except OSError:
            return 0

    @property
    def display_name(self) -> str:
        return self._path.name if self._path is not None else "未打开文档"

    def metadata(self) -> dict:
        if self._doc is None:
            return {}
        return dict(self._doc.metadata or {})

    def info(self) -> DocumentInfo:
        md = self.metadata()
        return DocumentInfo(
            path=self._path,
            title=md.get("title", "") or "",
            author=md.get("author", "") or "",
            subject=md.get("subject", "") or "",
            keyword=md.get("keywords", "") or "",
            creator=md.get("creator", "") or "",
            producer=md.get("producer", "") or "",
            created=md.get("creationDate", "") or "",
            page_count=self.page_count,
            encrypted=self._encrypted,
            file_size=self.file_size,
            version=str(md.get("format", "") or ""),
        )

    # ================= 打开 / 关闭 =================

    def open(self, path: Path, password: Optional[str] = None) -> None:
        """打开 PDF。加密文件需要密码；失败抛 PdfToolError 子类。

        先完整校验新文件，成功后再关闭旧文档，
        避免密码输错时把当前已打开的文档关掉。
        """
        path = Path(path)
        if not path.exists():
            raise PdfAccessError(f"文件不存在：{path}")
        try:
            doc = fitz.open(str(path))
        except Exception as exc:
            raise PdfCorruptError(f"{path}\n{exc}") from exc

        encrypted = bool(doc.needs_pass)
        if encrypted:
            if not password:
                doc.close()
                raise PdfPasswordRequired(f"{path.name} 需要密码才能打开。")
            # authenticate() 返回 0 表示密码错误；新版 PyMuPDF 认证成功后
            # needs_pass 仍可能保持为 1，因此不能再用它判断解锁状态。
            if doc.authenticate(password) <= 0:
                doc.close()
                raise PdfPasswordInvalid()

        if doc.page_count <= 0:
            doc.close()
            raise PdfCorruptError(f"文件没有任何页面：{path}")

        if self._doc is not None:
            try:
                self._doc.close()
            except Exception:
                pass

        self._doc = doc
        self._path = path
        self._password = password
        self._encrypted = encrypted
        self._modified = False
        self._token += 1
        self._version += 1
        self._snapshot = None
        self._snapshot_version = -1
        self._drop_render_copies()
        self._page_sizes.clear()
        self._page_rotations.clear()
        self.opened.emit()
        self.modified_changed.emit(False)

    def close(self) -> None:
        if self._doc is not None:
            # 文档关掉后文件就不该再被占着（用户可能马上要删/覆盖它）
            try:
                release_all_documents()
            except Exception:
                pass
            try:
                self._doc.close()
            except Exception:
                pass
            self._doc = None
            self._path = None
            self._password = None
            self._encrypted = False
            self._modified = False
            self._snapshot = None
            self._drop_render_copies()
            self._page_sizes.clear()
            self._page_rotations.clear()
            self._version += 1
            self.closed.emit()

    # ================= 页面几何 =================

    def page_size_pt(self, index: int) -> tuple[float, float]:
        """页面显示尺寸（已考虑 /Rotate），单位 pt。"""
        if self._doc is None:
            return (A4_WIDTH_PT, A4_HEIGHT_PT)
        if 0 <= index < len(self._page_sizes):
            return self._page_sizes[index]
        try:
            rect = self._doc.load_page(index).rect
            size = (float(rect.width), float(rect.height))
        except Exception:
            size = (A4_WIDTH_PT, A4_HEIGHT_PT)
        while len(self._page_sizes) <= index:
            self._page_sizes.append((A4_WIDTH_PT, A4_HEIGHT_PT))
        self._page_sizes[index] = size
        return size

    def page_rotation(self, index: int) -> int:
        if self._doc is None:
            return 0
        try:
            return int(self._doc.load_page(index).rotation) % 360
        except Exception:
            return 0

    def load_page(self, index: int):
        if self._doc is None:
            raise PdfToolError("请先打开 PDF")
        return self._doc.load_page(index)

    # ================= 渲染数据源 =================

    def render_source(self) -> RenderSource:
        if self._doc is None:
            raise PdfToolError("请先打开 PDF")
        if not self._modified and self._path is not None:
            return RenderSource(
                path=self._path, password=self._password, stamp=self._file_stamp(self._path)
            )
        # 已修改文档：导出一份临时副本给后台渲染。
        # 比 tobytes 内存快照快约 8 倍（400 页实测 1124ms → 110ms），
        # 而且后台线程能缓存这个文件的句柄，省掉每次重新解析。
        if self._render_copy is None or self._render_copy_version != self._version:
            self._export_render_copy()
        if self._render_copy is not None:
            # 副本是解密后的内容，不需要密码
            return RenderSource(
                path=self._render_copy, stamp=self._file_stamp(self._render_copy)
            )
        # 兜底：临时副本写不出来（磁盘满/无权限）时退回内存快照
        if self._snapshot is None or self._snapshot_version != self._version:
            copy = self._subset_copy()
            try:
                source_doc = copy if copy is not None else self._doc
                self._snapshot = source_doc.tobytes(garbage=0, deflate=False)
            finally:
                if copy is not None:
                    try:
                        copy.close()
                    except Exception:
                        pass
            self._snapshot_version = self._version
        return RenderSource(
            data=self._snapshot, password=self._password, stamp=(self._token, self._version)
        )

    def _export_render_copy(self) -> bool:
        """把当前（已修改）内容另存为一份临时 PDF，供后台线程渲染。

        每次都用**新文件名**：后台线程可能正拿着上一个副本的句柄，
        Windows 下覆盖会失败；换名则谁都不用等谁，旧文件留待下次清理。
        """
        if self._doc is None:
            return False
        self._sweep_render_copies()
        if len(self._render_copies) >= 12:
            # 旧副本一直删不掉（后台长期占用）：不再堆新文件，退回内存快照
            return False
        name = (
            f"pdftool_render_{os.getpid()}_{self._instance}_{self._token}_{self._version}.pdf"
        )
        path = Path(tempfile.gettempdir()) / name
        try:
            self._doc.save(str(path))
        except Exception:
            return False
        self._render_copy = path
        self._render_copy_version = self._version
        self._render_copies.append(path)
        _RENDER_TEMP_FILES.add(str(path))
        return True

    def _sweep_render_copies(self) -> None:
        """删掉不再使用的渲染副本；还被后台开着的留着下次再删。"""
        keep = self._render_copy
        for path in list(self._render_copies):
            if path == keep:
                continue
            try:
                path.unlink()
            except OSError:
                continue
            self._render_copies.remove(path)
            _RENDER_TEMP_FILES.discard(str(path))

    def _drop_render_copies(self) -> None:
        """文档关闭/已保存：副本全部作废（删不掉的交给退出时兜底）。"""
        self._render_copy = None
        self._render_copy_version = -1
        self._sweep_render_copies()

    def _file_stamp(self, path: Optional[Path]) -> tuple:
        """文件当前的 (修改时间, 大小)：渲染线程据此判断缓存的句柄是否过期。"""
        if path is None:
            return ()
        try:
            stat = os.stat(path)
            return (stat.st_mtime_ns, stat.st_size)
        except OSError:
            return ()

    def invalidate_snapshot(self) -> None:
        self._snapshot = None
        self._drop_render_copies()

    # ================= 状态变更 =================

    def _touch(self, structural: bool = False, page: Optional[int] = None) -> None:
        self._modified = True
        self._version += 1
        self._snapshot = None
        if structural:
            # 只有页面结构变化才会改变页面尺寸，批注/文字改动不必清空尺寸缓存
            self._page_sizes.clear()
        self.modified_changed.emit(True)
        if structural:
            self.reset.emit()
        elif page is not None:
            self.page_content_changed.emit(page)
        else:
            self.content_changed.emit()

    def mark_page_content_changed(self, page: int) -> None:
        """批注变动后调用。"""
        self._touch(page=page)

    def mark_content_changed(self) -> None:
        """批量修改（如整册水印）完成后只触发一次全量刷新。"""
        if self._doc is None:
            return
        self._touch()

    def _subset_copy(self) -> Optional["fitz.Document"]:
        """返回一份做过字体子集化的副本，工作文档不受影响；失败返回 None。

        不能直接对工作文档调用 subset_fonts()：它会把字体裁成只含当前用到的
        字形，之后再用同一族字体改写文字时会复用这个残缺字体，新字形画不出来
        （文字仍能被提取，但页面上看不见）。

        副本的来源按快慢排序取用（实测 150 页文档）：
        - 未修改 → 直接从原文件打开：约 4ms；
        - 已修改且有渲染副本 → 从副本文件打开：约 4ms；
        - 已修改但还没有副本 → 先导出一份（约 30ms，渲染线程随后也能用上）；
        - 兜底 → tobytes 序列化到内存再解析：约 180ms（比从文件打开慢 40 倍）。
        """
        if self._doc is None:
            return None
        copy = None
        # 必须是"和内存内容一致"的文件：未修改时原文件就是内存内容；
        # 已修改时必须用版本号对得上的渲染副本，否则会把修改丢掉。
        if self._modified:
            source_path = self._render_copy if self._render_copy_version == self._version else None
            if source_path is None and self._export_render_copy():
                source_path = self._render_copy
        else:
            source_path = self._path
        if source_path is not None:
            try:
                copy = fitz.open(str(source_path))
                if copy.needs_pass:
                    if not self._password or not copy.authenticate(self._password):
                        copy.close()
                        copy = None
            except Exception:
                if copy is not None:
                    try:
                        copy.close()
                    except Exception:
                        pass
                copy = None
        if copy is None:
            try:
                copy = fitz.open(stream=self._doc.tobytes(garbage=0, deflate=False), filetype="pdf")
            except Exception:
                return None
        try:
            if _has_embedded_fonts(copy):
                copy.subset_fonts()
        except Exception:
            pass
        return copy

    # ================= 页面操作（破坏性） =================

    def delete_pages(self, indices: Iterable[int]) -> int:
        if self._doc is None:
            return 0
        valid = sorted({i for i in indices if 0 <= i < self.page_count}, reverse=True)
        if not valid:
            return 0
        if len(valid) >= self.page_count:
            raise PdfToolError("不能删除全部页面", "请至少保留一页。")
        for index in valid:
            self._doc.delete_page(index)
        self._touch(structural=True)
        return len(valid)

    def move_page(self, source_index: int, target_index: int) -> bool:
        if self._doc is None:
            return False
        count = self.page_count
        if not (0 <= source_index < count) or not (0 <= target_index < count):
            return False
        if source_index == target_index:
            return False
        self._doc.move_page(source_index, target_index)
        self._touch(structural=True)
        return True

    def rotate_pages(self, indices: Iterable[int], delta: int) -> int:
        if self._doc is None:
            return 0
        changed = 0
        for index in sorted({i for i in indices if 0 <= i < self.page_count}):
            page = self._doc.load_page(index)
            page.set_rotation((int(page.rotation) + delta) % 360)
            changed += 1
        if changed:
            # 旋转会交换 page.rect 的宽高，缓存的页面尺寸必须作废
            self._page_sizes.clear()
            self._touch()
        return changed

    def insert_blank_page(self, index: int, width: float = A4_WIDTH_PT, height: float = A4_HEIGHT_PT) -> None:
        if self._doc is None:
            return
        index = max(0, min(index, self.page_count))
        self._doc.insert_page(index, width=width, height=height)
        self._touch(structural=True)

    def insert_pdf(self, other_path: Path, index: int) -> int:
        """把另一个 PDF 的全部页面插入到 index 位置之前。"""
        if self._doc is None:
            return 0
        other_path = Path(other_path)
        if not other_path.exists():
            raise PdfAccessError(f"文件不存在：{other_path}")
        if self._modified:
            # PyMuPDF 限制：源文档存在未保存修改时 insert_pdf 可能失败，先物化
            self._materialize()
        other = None
        try:
            other = fitz.open(str(other_path))
            if other.needs_pass:
                raise PdfPasswordRequired(f"待插入的 PDF 已加密：{other_path.name}")
            added = other.page_count
            self._doc.insert_pdf(other, start_at=max(0, min(index, self.page_count)))
        except PdfToolError:
            raise
        except Exception as exc:
            raise PdfToolError("插入 PDF 失败", f"{other_path}\n{exc}") from exc
        finally:
            if other is not None:
                try:
                    other.close()
                except Exception:
                    pass
        self._touch(structural=True)
        return added

    def _materialize(self) -> None:
        """把当前内存文档序列化再重新打开，规避 PyMuPDF 的增量修改限制。"""
        if self._doc is None:
            return
        data = self._doc.tobytes(garbage=0, deflate=False)
        self._doc.close()
        doc = fitz.open(stream=data, filetype="pdf")
        if doc.needs_pass and self._password:
            doc.authenticate(self._password)
        self._doc = doc

    # ================= 元信息 =================

    def set_metadata(self, title: str, author: str, subject: str) -> None:
        if self._doc is None:
            return
        md = dict(self._doc.metadata or {})
        md["title"] = title
        md["author"] = author
        md["subject"] = subject
        self._doc.set_metadata(md)
        self._touch()

    # ================= 保存 =================

    def _encryption_arg(self) -> int:
        if self._encrypted:
            return fitz.PDF_ENCRYPT_KEEP
        # 新版 PyMuPDF 不再接受 None，必须显式传入不加密常量
        return fitz.PDF_ENCRYPT_NONE

    def save(self, target: Path) -> Path:
        """安全保存：同目录临时文件 → 校验 → 关闭当前文档 → 原子替换 → 重新打开。"""
        if self._doc is None:
            raise PdfToolError("没有可保存的文档")
        target = Path(target)
        try:
            target = target.resolve()
        except OSError:
            pass
        parent = target.parent
        ensure_writable_dir(parent)

        estimated = max(self.file_size, 4 * 1024 * 1024)
        ensure_free_space(parent, estimated)

        # 后台渲染线程可能正拿着这个文件的句柄：Windows 下会拦住 os.replace，
        # 所以先让它们统统放手（排队中的渲染也会一并作废，省得白等）。
        release_all_documents()

        fd, tmp_name = tempfile.mkstemp(prefix=f"~{target.stem}.", suffix=".pdftool.tmp.pdf", dir=str(parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        # 在副本上做字体子集化，避免把工作文档里的字体裁成残缺字形。
        # 但这份副本（导出 + 重新解析）要花掉约 70ms，而没有嵌入字体的文档
        # 子集化本来就是空跑 —— 先花 0.4ms 探一下字体，没有就直接存工作文档。
        copy = None
        try:
            if _has_embedded_fonts(self._doc):
                copy = self._subset_copy()
        except Exception:
            copy = None
        try:
            writer = copy if copy is not None else self._doc
            writer.save(
                str(tmp_path),
                garbage=SAVE_GARBAGE_LEVEL,
                deflate=SAVE_DEFLATE,
                encryption=self._encryption_arg(),
            )
        except Exception as exc:
            self._remove_file(tmp_path)
            raise PdfToolError("保存失败", f"写入临时文件失败：{exc}") from exc
        finally:
            if copy is not None:
                try:
                    copy.close()
                except Exception:
                    pass

        old_path = self._path
        # Windows 下必须先关闭，否则无法替换被占用的原文件
        self._doc.close()
        self._doc = None
        try:
            os.replace(str(tmp_path), str(target))
        except OSError as exc:
            self._remove_file(tmp_path)
            self._reopen_quietly(old_path)
            raise PdfToolError(
                "保存失败",
                f"无法替换目标文件（可能被占用或权限不足）：{target}\n{exc}",
            ) from exc

        self._path = target
        try:
            doc = fitz.open(str(target))
            if doc.needs_pass:
                if not self._password or not doc.authenticate(self._password):
                    doc.close()
                    raise PdfToolError("重新打开失败", "保存后的文件需要密码，请重新打开该文件。")
            self._doc = doc
        except PdfToolError:
            raise
        except Exception as exc:
            raise PdfToolError("保存后重新打开失败", f"{target}\n{exc}") from exc

        self._modified = False
        self._version += 1
        self._snapshot = None
        self._drop_render_copies()
        self._page_sizes.clear()
        self.modified_changed.emit(False)
        self.reset.emit()
        return target

    def _reopen_quietly(self, path: Optional[Path]) -> None:
        if path is None:
            return
        try:
            doc = fitz.open(str(path))
            if doc.needs_pass:
                if not self._password or doc.authenticate(self._password) <= 0:
                    doc.close()
                    self._doc = None
                    return
            self._doc = doc
        except Exception:
            self._doc = None

    @staticmethod
    def _remove_file(path: Path) -> None:
        try:
            path.unlink()
        except OSError:
            pass
