"""Summarize two completed, independently recorded RGB runs; no accuracy claim."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_root', type=Path)
    args = parser.parse_args()
    root = args.result_root.resolve()
    before = load(root/'before_analysis/summary.json')['runs']['video8_before']
    after = load(root/'after_analysis/summary.json')['runs']['video8_after']
    assert before['source'] == after['source'] == 'video8.mp4'
    assert before['video_metadata'] == after['video_metadata']
    metrics = []
    for label, key, unit in (
            ('位置与朝向都有输出', 'position_and_heading', '%'),
            ('只有朝向，没有位置', 'heading_only', '%'),
            ('位置与朝向都未输出', 'unknown', '%')):
        metrics.append(dict(label=label, before=before['source_pts_percent'][key],
                            after=after['source_pts_percent'][key], unit=unit,
                            basis='source video duration, dropped frames counted as unknown'))
    metrics.append(dict(label='最长连续没有位置',
                        before=before['longest_no_position_after_first_position']['duration_s'],
                        after=after['longest_no_position_after_first_position']['duration_s'],
                        unit='秒', basis='source timestamps after first position'))
    for key, label in [('confirmed', '新确认导航'), ('continued', '沿旧路线短时计算'), ('held', '保留上次指令')]:
        metrics.append(dict(label=label, before=before['navigation']['mode_percent'][key],
                            after=after['navigation']['mode_percent'][key], unit='%',
                            basis='received pose events, not video duration or accuracy'))
    bui = load(root/'video8_before/ui_summary.json')['counts']
    aui = load(root/'video8_after/ui_summary.json')['counts']
    metrics.append(dict(label='提示文字切换', before=bui['text_changes'], after=aui['text_changes'],
                        unit='次', basis='production DOM functions replayed on received events'))
    output = dict(source='video8.mp4', metrics=metrics,
                  limits='Output availability and consistency only. No surveyed position or heading truth; no meter-accuracy or correct-navigation rate.',
                  video8_used_for_mapping=False)
    (root/'comparison.json').write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    image = Image.new('RGB', (1120, 830), '#f4f6f1')
    draw = ImageDraw.Draw(image)
    def text(x, y, value, size=24, color='#21433f', bold=False):
        font = ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc', size)
        draw.text((x, y), str(value), font=font, fill=color)
    text(40, 28, 'video8 · 同一段视频，真实 RGB 输入对比', 32, bold=True)
    text(40, 79, 'video8 未参与两张地图的重建；没有用预存位姿替代本次计算。', 21)
    text(44, 133, '指标', bold=True)
    text(600, 133, '补拍前', bold=True)
    text(840, 133, '加入 sample6 后', bold=True)
    for index, row in enumerate(metrics):
        y = 183 + index*63
        draw.rounded_rectangle((30, y-4, 1090, y+49), radius=8, fill='white')
        text(44, y+7, row['label'])
        for x, key in ((600, 'before'), (840, 'after')):
            value = f"{row[key]:.2f}" if row['unit'] != '次' else str(row[key])
            text(x, y+7, value+' '+row['unit'], color='#087f79' if key == 'after' else '#526662')
    text(40, 704, '前三项按原视频时长统计；三类导航按接收的定位事件统计。', 20)
    text(40, 742, '有输出 ≠ 测量准确。沿用提示不算新确认导航；没有米级真值。', 20)
    text(40, 780, '单次 CPU 实测，负载与丢帧会影响结果。', 18, '#667b74')
    image.save(root/'comparison.png')
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
