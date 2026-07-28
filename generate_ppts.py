"""Generate 1-minute (3 slides) and 5-minute (6 slides) PPTs.

Shares image assets from output/github_assets/.
"""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Cm, Inches, Pt

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "output" / "github_assets"
OUT = ROOT / "output"

# ── Shared image paths ───────────────────────────────────────────────────────

HERO = ROOT / "output" / "spot_project_hero.png"
STEREO = ASSETS / "02_stereo_depth_combo.png"
FUSION = ASSETS / "03_four_view_fusion.png"
HEIGHT = ASSETS / "04_height_field_result.png"
CAMERA = ASSETS / "05_camera_coordinate.png"
FAILURE = ASSETS / "06_failure_fix_comparison.png"

# ── Helpers ───────────────────────────────────────────────────────────────────

TITLE_TOP = Cm(1.0)
TITLE_H = Cm(2.0)
W = Inches(13.333)
H = Inches(7.5)

def add_bg(prs):
    """Dark background for all slides."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(0x1A, 0x1A, 0x2E)
    return slide

def add_title(slide, text, left=Cm(1.5), top=Cm(0.6), width=Cm(23), height=Cm(1.8)):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(30)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    p.alignment = PP_ALIGN.LEFT
    return txBox

def add_subtitle(slide, text, left=Cm(1.5), top=Cm(2.5), width=Cm(23), height=Cm(1.2)):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(16)
    p.font.color.rgb = RGBColor(0xAA, 0xAA, 0xCC)
    p.alignment = PP_ALIGN.LEFT
    return txBox

def add_body(slide, lines, left=Cm(1.5), top=Cm(4.0), width=Cm(23), height=Cm(8)):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = line
        p.font.size = Pt(14)
        p.font.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
        p.space_after = Pt(8)
    return txBox

def add_image(slide, img_path, left, top, width=None, height=None):
    if img_path.exists():
        kwargs = {"left": left, "top": top}
        if width:
            kwargs["width"] = width
        if height:
            kwargs["height"] = height
        return slide.shapes.add_picture(str(img_path), **kwargs)
    else:
        # placeholder text
        txBox = slide.shapes.add_textbox(left, top, Cm(10), Cm(3))
        tf = txBox.text_frame
        p = tf.paragraphs[0]
        p.text = f"[Image: {img_path.name}]"
        p.font.size = Pt(12)
        p.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
        return txBox

def add_big_number(slide, number, label, left, top, color=RGBColor(0x22, 0x8B, 0x22)):
    txBox = slide.shapes.add_textbox(left, top, Cm(8), Cm(3))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = number
    p.font.size = Pt(48)
    p.font.bold = True
    p.font.color.rgb = color
    p.alignment = PP_ALIGN.CENTER
    p2 = tf.add_paragraph()
    p2.text = label
    p2.font.size = Pt(14)
    p2.font.color.rgb = RGBColor(0xAA, 0xAA, 0xCC)
    p2.alignment = PP_ALIGN.CENTER
    return txBox

def add_footer(slide, page_num, total):
    txBox = slide.shapes.add_textbox(Cm(22), Cm(17.5), Cm(4), Cm(0.8))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = f"{page_num} / {total}"
    p.font.size = Pt(9)
    p.font.color.rgb = RGBColor(0x66, 0x66, 0x88)
    p.alignment = PP_ALIGN.RIGHT

def add_accent_bar(slide, left, top, width, height, color=RGBColor(0xE3, 0x72, 0x22)):
    shape = slide.shapes.add_shape(
        1,  # MSO_SHAPE.RECTANGLE
        left, top, width, height
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape


# ═══════════════════════════════════════════════════════════════════════════════
# 1-MINUTE PPT (3 slides)
# ═══════════════════════════════════════════════════════════════════════════════

def make_1min():
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H

    # ── Slide 1: Problem & Goal ──
    slide = add_bg(prs)
    add_accent_bar(slide, Cm(1.5), Cm(0.4), Cm(3), Cm(0.15))
    add_title(slide, "Spot 双目视觉 · 不规则土堆体积测量")
    add_subtitle(slide, "问题：机器狗搭载双目相机，从多方向非接触测量施工现场不规则土堆的体积")

    add_body(slide, [
        "■ 平台：Boston Dynamics Spot (Webots R2025a 仿真)",
        "■ 传感器：前置双目相机（基线 0.10 m，分辨率 640×480，FOV 60°）",
        "■ 目标：四视角采集 → 立体匹配 → 点云融合 → 体积测量",
        "■ 核心挑战：自体遮挡、相机光心 ≠ 机身位姿、不规则形状",
    ], top=Cm(5.5))

    add_image(slide, HERO, Cm(11), Cm(3.2), width=Cm(15))

    # Slide number indicator
    add_accent_bar(slide, Cm(0), Cm(17.5), Cm(1.5), Cm(0.05), RGBColor(0xE3, 0x72, 0x22))
    txBox = slide.shapes.add_textbox(Cm(0.2), Cm(17.6), Cm(1.2), Cm(0.6))
    p = txBox.text_frame.paragraphs[0]
    p.text = "1 / 3"
    p.font.size = Pt(8)
    p.font.color.rgb = RGBColor(0x88, 0x88, 0xAA)

    # ── Slide 2: Technical Pipeline ──
    slide = add_bg(prs)
    add_accent_bar(slide, Cm(1.5), Cm(0.4), Cm(3), Cm(0.15))
    add_title(slide, "技术链路")

    add_body(slide, [
        "StereoSGBM 视差计算  →  像素反投影为相机点云",
        "    ↓",
        "四视角世界坐标融合（T_WC = T_WB · T_BC）",
        "    ↓",
        "RANSAC 地面平面识别  →  DBSCAN 目标聚类",
        "    ↓",
        "二维高度场（中位数共识，5 mm 网格）",
        "    ↓",
        "体素向下填充  →  占据体素 × 单个体积 = 总体积",
    ], top=Cm(4.0), height=Cm(10))

    add_image(slide, STEREO, Cm(11), Cm(3.5), width=Cm(14))

    add_accent_bar(slide, Cm(0), Cm(17.5), Cm(1.5), Cm(0.05), RGBColor(0xE3, 0x72, 0x22))
    txBox = slide.shapes.add_textbox(Cm(0.2), Cm(17.6), Cm(1.2), Cm(0.6))
    p = txBox.text_frame.paragraphs[0]
    p.text = "2 / 3"
    p.font.size = Pt(8)
    p.font.color.rgb = RGBColor(0x88, 0x88, 0xAA)

    # ── Slide 3: Results & Key Contribution ──
    slide = add_bg(prs)
    add_accent_bar(slide, Cm(1.5), Cm(0.4), Cm(3), Cm(0.15))
    add_title(slide, "结果与关键贡献")

    add_big_number(slide, "11.309 L", "真值 11.428 L", Cm(1.5), Cm(4.5))
    add_big_number(slide, "1.045%", "相对误差", Cm(10), Cm(4.5), RGBColor(0x22, 0x8B, 0x22))
    add_big_number(slide, "~24% → 1.045%", "误差降低（修复相机外参）", Cm(18.5), Cm(4.5), RGBColor(0xE3, 0x72, 0x22))

    add_body(slide, [
        "核心贡献：",
        "• 建立完整双目视觉体积测量管线（仿真 → 算法 → 验证）",
        "• 发现并修复相机安装位姿错误：机身 COM ≠ 相机光心，",
        "  需通过 T_WC = T_WB × T_BC 正确传递外参",
        "• 针对低矮缓坡土堆采用中位数高度共识代替最大值，防止 SGBM 离群点抬高体积",
        "• OBB 方法误差 350%，高度场 + 体素积分降至 1.045%",
    ], top=Cm(9.5))

    add_accent_bar(slide, Cm(0), Cm(17.5), Cm(1.5), Cm(0.05), RGBColor(0xE3, 0x72, 0x22))
    txBox = slide.shapes.add_textbox(Cm(0.2), Cm(17.6), Cm(1.2), Cm(0.6))
    p = txBox.text_frame.paragraphs[0]
    p.text = "3 / 3"
    p.font.size = Pt(8)
    p.font.color.rgb = RGBColor(0x88, 0x88, 0xAA)

    path = OUT / "Spot双目视觉_1分钟版.pptx"
    prs.save(str(path))
    print(f"  -> {path.name}")


# ═══════════════════════════════════════════════════════════════════════════════
# 5-MINUTE PPT (6 slides)
# ═══════════════════════════════════════════════════════════════════════════════

def make_5min():
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H

    # ── Slide 1: Project Background ──
    slide = add_bg(prs)
    add_accent_bar(slide, Cm(1.5), Cm(0.4), Cm(3), Cm(0.15))
    add_title(slide, "项目背景与系统目标")
    add_subtitle(slide, "Spot 机器狗双目视觉系统 · 非接触式土方体积测量")

    add_body(slide, [
        "应用场景：",
        "• 施工现场土方量快速估算",
        "• 矿山堆料体积盘库",
        "• 灾后废墟体积评估",
        "",
        "为什么需要这个系统？",
        "• 传统方法：全站仪/GNSS 逐点测量，耗时且危险",
        "• 无人机方案：受 GPS 遮挡影响，室内或地下不可用",
        "• 地面机器人：可进入复杂地形，近距离高精度采集",
        "",
        "本项目目标：",
        "在 Webots 仿真中，用 Spot 搭载双目相机完成四视角采集和体积估算，",
        "建立可验证的端到端管线，为真实部署提供方法论基础。",
    ], top=Cm(4.0), width=Cm(12))

    add_image(slide, HERO, Cm(14), Cm(3.5), width=Cm(11.5))
    add_footer(slide, 1, 6)

    # ── Slide 2: Spot Stereo System & 4-View Capture ──
    slide = add_bg(prs)
    add_accent_bar(slide, Cm(1.5), Cm(0.4), Cm(3), Cm(0.15))
    add_title(slide, "Spot 双目系统及四视角采集方案")

    add_body(slide, [
        "双目相机安装：",
        "• 前伸 0.58 m（防止机身进入视野）",
        "• 抬高 0.18 m（获得更好的地面观测角度）",
        "• 下俯 0.58 rad ≈ 33°（对准前方地面）",
        "• 基线 B = 0.10 m",
        "",
        "四视角采集方案：",
        "• Spot 在土堆周围四位置停驻",
        "• 前(0°)、右(90°)、后(180°)、左(-90°)",
        "• 每位置同步采集左右图 + 真值深度",
        "• 记录相机世界位姿用于后续融合",
    ], top=Cm(4.0), width=Cm(11))

    add_image(slide, CAMERA, Cm(13), Cm(3.2), width=Cm(13))
    add_footer(slide, 2, 6)

    # ── Slide 3: Stereo Depth & Multi-View Fusion ──
    slide = add_bg(prs)
    add_accent_bar(slide, Cm(1.5), Cm(0.4), Cm(3), Cm(0.15))
    add_title(slide, "双目深度、点云融合与目标分割")

    add_image(slide, STEREO, Cm(0.3), Cm(2.8), width=Cm(13.0))

    add_body(slide, [
        "Stereo → Depth：",
        "• OpenCV StereoSGBM，视差搜索 0-256 px",
        "• Z = f·B / d，有效深度约 0.5-2.5 m",
        "• 四视角有效视差率：64.7% – 80.9%",
        "",
        "Multi-View Fusion：",
        "• 各视角像素 → 相机坐标 →  世界坐标（使用相机真实位姿）",
        "• 四视角统一世界坐标系拼接",
        "",
        "Object Segmentation：",
        "• RANSAC 拟合地面平面（distance_threshold = 8 mm）",
        "• DBSCAN 聚类寻找土堆核心（eps = 25 mm, min_points = 18）",
        "• 从核心出发恢复低矮缓坡边缘点",
    ], top=Cm(4.0), width=Cm(13.0), left=Cm(14.0))

    add_image(slide, FUSION, Cm(0.3), Cm(11.5), width=Cm(12.5))
    add_footer(slide, 3, 6)

    # ── Slide 4: Height Field & Voxel Integration ──
    slide = add_bg(prs)
    add_accent_bar(slide, Cm(1.5), Cm(0.4), Cm(3), Cm(0.15))
    add_title(slide, "高度场与体素积分方法")

    add_image(slide, HEIGHT, Cm(0.3), Cm(2.5), width=Cm(16))

    add_body(slide, [
        "为什么不用 OBB？",
        "• 不规则土堆的 OBB 体积误差可达 350%",
        "• OBB 无法刻画缓坡、凹陷和局部缺失",
        "",
        "高度场 + 体素积分：",
        "1. 在目标水平框架内建立 5 mm 规则网格",
        "2. 每个格子取多视角点的高度中位数（非最大值）",
        "   → 防止单个 SGBM 离群点抬高整列",
        "3. 高度向下填充至 RANSAC 地面平面",
        "4. 体素数量 × (5 mm)³ = 体积",
        "",
        "结果：90,470 个占具体素 → 11.309 L",
    ], top=Cm(4.5), width=Cm(11.5), left=Cm(13.5))
    add_footer(slide, 4, 6)

    # ── Slide 5: Key Failure & Fix ──
    slide = add_bg(prs)
    add_accent_bar(slide, Cm(1.5), Cm(0.4), Cm(3), Cm(0.15), RGBColor(0xCC, 0x33, 0x33))
    add_title(slide, "关键故障：自体遮挡与光心位姿规划错误")

    add_image(slide, FAILURE, Cm(0.3), Cm(2.5), width=Cm(16))

    add_body(slide, [
        "故障 1：相机光心 ≠ 机身位姿",
        "• 早期实现直接用机身位置当相机光心位置",
        "• 实际光心在机身前 0.58 m、上 0.18 m 处",
        "• 导致点云整体偏移，融合错位",
        "• 修复：T_WC = T_WB × T_BC，从 Supervisor API 获取真实相机位姿",
        "",
        "故障 2：自体遮挡",
        "• 早期相机装于机身正上方，部分视角拍到机身黄色外壳",
        "• 修复：相机前伸 0.58 m + 四正交视角覆盖全部侧面",
        "",
        "故障 3：OBB 方法不适配",
        "• 直接 OBB 对不规则土堆误差 350%，trimmed OBB 仍有 235%",
        "• 修复：切换为高度场 + 体素积分，误差降至 1.045%",
    ], top=Cm(4.3), width=Cm(11.5), left=Cm(13.5))
    add_footer(slide, 5, 6)

    # ── Slide 6: Final Results, Limitations & Next Steps ──
    slide = add_bg(prs)
    add_accent_bar(slide, Cm(1.5), Cm(0.4), Cm(3), Cm(0.15), RGBColor(0x22, 0x8B, 0x22))
    add_title(slide, "最终结果、局限性与真实部署计划")

    add_big_number(slide, "11.309 L", "真值 11.428 L", Cm(1.0), Cm(3.5))
    add_big_number(slide, "1.045%", "相对误差", Cm(9), Cm(3.5), RGBColor(0x22, 0x8B, 0x22))
    add_big_number(slide, "90,470", "占具体素 @ 5 mm", Cm(17.5), Cm(3.5), RGBColor(0x55, 0x55, 0xCC))

    add_body(slide, [
        "当前局限：",
        "• 网格非严格 watertight（marching cubes 直接生成）",
        "• 四固定位置采集，非连续行走",
        "• 全仿真验证，未使用真实相机和真实土堆",
        "",
        "下一阶段计划：",
        "1. 引入 TSDF 融合生成严格封闭网格",
        "2. 实现行走中连续采集与 SLAM 位姿估计",
        "3. 迁移至真实 Spot + Intel RealSense/双目相机",
        "4. 真实土堆实验：设计已知体积的标定土堆，",
        "   对比激光扫描/全站仪测量结果",
        "5. 支持多土堆场景和动态变化检测",
    ], top=Cm(8.0), width=Cm(25.5))

    add_image(slide, HEIGHT, Cm(14), Cm(3.5), width=Cm(11.5))
    add_footer(slide, 6, 6)

    path = OUT / "Spot双目视觉_5分钟版.pptx"
    prs.save(str(path))
    print(f"  -> {path.name}")


# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Generating PPTs...")
    make_1min()
    make_5min()
    print("Done.")
