#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ECharts图形报表工具类
支持饼图、柱状图、折线图等图表类型的动态渲染
"""

import json
import os
from typing import Dict, List, Any, Optional
from datetime import datetime


class EChartsReportTool:
    """ECharts报表工具类"""
    
    def __init__(self):
        """初始化ECharts报表工具"""
        self.colors = [
            '#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7',
            '#DDA0DD', '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9',
            '#F8C471', '#82E0AA', '#F1948A', '#85C1E9', '#F7DC6F'
        ]
    
    def generate_pie_chart(self, data: List[Dict[str, Any]], 
                          title: str = "饼图分析",
                          subtitle: str = "",
                          theme: str = "default") -> Dict[str, Any]:
        """生成饼图报表配置"""
        
        # 提取数据和标签
        labels = [item.get('name', item.get('label', f'项目{i+1}')) for i, item in enumerate(data)]
        values = [item.get('value', item.get('count', 0)) for item in data]
        
        # 自动生成颜色
        pie_colors = self.colors[:len(data)]
        
        config = {
            "title": {
                "text": title,
                "subtext": subtitle,
                "left": "center",
                "textStyle": {
                    "color": "#333",
                    "fontSize": 18,
                    "fontWeight": "bold"
                },
                "subtextStyle": {
                    "color": "#666",
                    "fontSize": 12
                }
            },
            "tooltip": {
                "trigger": "item",
                "formatter": "{a} <br/>{b}: {c} ({d}%)"
            },
            "legend": {
                "orient": "vertical",
                "left": "left",
                "data": labels,
                "textStyle": {
                    "color": "#333"
                }
            },
            "series": [
                {
                    "name": title,
                    "type": "pie",
                    "radius": ["40%", "70%"],
                    "center": ["60%", "50%"],
                    "data": [
                        {"value": values[i], "name": labels[i]} 
                        for i in range(len(labels))
                    ],
                    "emphasis": {
                        "itemStyle": {
                            "shadowBlur": 10,
                            "shadowOffsetX": 0,
                            "shadowColor": "rgba(0, 0, 0, 0.5)"
                        }
                    },
                    "itemStyle": {
                        "borderRadius": 8,
                        "borderColor": "#fff",
                        "borderWidth": 2
                    },
                    "label": {
                        "show": True,
                        "position": "outside",
                        "formatter": "{b}: {d}%"
                    },
                    "labelLine": {
                        "show": True
                    }
                }
            ],
            "color": pie_colors,
            "backgroundColor": "transparent"
        }
        
        return config
    
    def generate_bar_chart(self, data: List[Dict[str, Any]], 
                          title: str = "柱状图分析",
                          subtitle: str = "",
                          x_axis_name: str = "类别",
                          y_axis_name: str = "数值") -> Dict[str, Any]:
        """生成柱状图报表配置"""
        
        categories = [item.get('name', item.get('category', f'类别{i+1}')) for i, item in enumerate(data)]
        values = [item.get('value', item.get('count', 0)) for item in data]
        
        config = {
            "title": {
                "text": title,
                "subtext": subtitle,
                "left": "center",
                "textStyle": {
                    "color": "#333",
                    "fontSize": 18,
                    "fontWeight": "bold"
                }
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {
                    "type": "shadow"
                }
            },
            "grid": {
                "left": "3%",
                "right": "4%",
                "bottom": "3%",
                "containLabel": True
            },
            "xAxis": {
                "type": "category",
                "data": categories,
                "name": x_axis_name,
                "nameLocation": "middle",
                "nameGap": 30,
                "axisLabel": {
                    "interval": 0,
                    "rotate": 45 if len(categories) > 5 else 0
                }
            },
            "yAxis": {
                "type": "value",
                "name": y_axis_name,
                "nameLocation": "middle",
                "nameGap": 50
            },
            "series": [
                {
                    "name": title,
                    "type": "bar",
                    "data": values,
                    "itemStyle": {
                        "color": {
                            "type": "linear",
                            "x": 0,
                            "y": 0,
                            "x2": 0,
                            "y2": 1,
                            "colorStops": [
                                {"offset": 0, "color": self.colors[0]},
                                {"offset": 1, "color": self.colors[1]}
                            ]
                        },
                        "borderRadius": [4, 4, 0, 0]
                    },
                    "emphasis": {
                        "itemStyle": {
                            "shadowBlur": 10,
                            "shadowOffsetX": 0,
                            "shadowColor": "rgba(0, 0, 0, 0.5)"
                        }
                    },
                    "label": {
                        "show": True,
                        "position": "top",
                        "formatter": "{c}"
                    }
                }
            ],
            "backgroundColor": "transparent"
        }
        
        return config
    
    def generate_line_chart(self, data: List[Dict[str, Any]], 
                           title: str = "折线图分析",
                           subtitle: str = "",
                           x_axis_name: str = "时间",
                           y_axis_name: str = "数值") -> Dict[str, Any]:
        """生成折线图报表配置"""
        
        # 处理时间序列数据
        if data and 'date' in data[0]:
            x_data = [item['date'] for item in data]
            y_data = [item.get('value', item.get('count', 0)) for item in data]
        else:
            x_data = [f"第{i+1}期" for i in range(len(data))]
            y_data = [item.get('value', item.get('count', 0)) for item in data]
        
        config = {
            "title": {
                "text": title,
                "subtext": subtitle,
                "left": "center",
                "textStyle": {
                    "color": "#333",
                    "fontSize": 18,
                    "fontWeight": "bold"
                }
            },
            "tooltip": {
                "trigger": "axis"
            },
            "grid": {
                "left": "3%",
                "right": "4%",
                "bottom": "3%",
                "containLabel": True
            },
            "xAxis": {
                "type": "category",
                "boundaryGap": False,
                "data": x_data,
                "name": x_axis_name,
                "nameLocation": "middle",
                "nameGap": 30
            },
            "yAxis": {
                "type": "value",
                "name": y_axis_name,
                "nameLocation": "middle",
                "nameGap": 50
            },
            "series": [
                {
                    "name": title,
                    "type": "line",
                    "stack": "Total",
                    "smooth": True,
                    "lineStyle": {
                        "width": 3,
                        "color": self.colors[0]
                    },
                    "areaStyle": {
                        "opacity": 0.3,
                        "color": {
                            "type": "linear",
                            "x": 0,
                            "y": 0,
                            "x2": 0,
                            "y2": 1,
                            "colorStops": [
                                {"offset": 0, "color": self.colors[0]},
                                {"offset": 1, "color": "rgba(0, 0, 0, 0)"}
                            ]
                        }
                    },
                    "emphasis": {
                        "focus": "series"
                    },
                    "data": y_data,
                    "symbol": "circle",
                    "symbolSize": 8
                }
            ],
            "backgroundColor": "transparent"
        }
        
        return config
    
    def generate_heatmap_chart(self, data: List[Dict[str, Any]], 
                              title: str = "热力图分析",
                              subtitle: str = "") -> Dict[str, Any]:
        """生成热力图报表配置"""
        
        config = {
            "title": {
                "text": title,
                "subtext": subtitle,
                "left": "center",
                "textStyle": {
                    "color": "#333",
                    "fontSize": 18,
                    "fontWeight": "bold"
                }
            },
            "tooltip": {
                "position": "top"
            },
            "grid": {
                "height": "50%",
                "top": "10%"
            },
            "xAxis": {
                "type": "category",
                "data": [item.get('x', f'X{i+1}') for i, item in enumerate(data[:10])],
                "splitArea": {
                    "show": True
                }
            },
            "yAxis": {
                "type": "category",
                "data": [item.get('y', f'Y{i+1}') for i in range(7)],
                "splitArea": {
                    "show": True
                }
            },
            "visualMap": {
                "min": 0,
                "max": max([item.get('value', 0) for item in data]) if data else 100,
                "calculable": True,
                "orient": "horizontal",
                "left": "center",
                "bottom": "15%"
            },
            "series": [
                {
                    "name": title,
                    "type": "heatmap",
                    "data": [
                        [i % 10, i // 10, item.get('value', 0)] 
                        for i, item in enumerate(data[:70])
                    ],
                    "emphasis": {
                        "itemStyle": {
                            "shadowBlur": 10,
                            "shadowColor": "rgba(0, 0, 0, 0.5)"
                        }
                    }
                }
            ],
            "backgroundColor": "transparent"
        }
        
        return config
    
    def generate_dashboard_config(self, charts_data: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """生成仪表盘配置（多个图表组合）"""
        
        dashboard_config = {
            "title": {
                "text": "AI数据分析仪表盘",
                "subtext": "实时数据可视化分析",
                "left": "center",
                "textStyle": {
                    "color": "#fff",
                    "fontSize": 24,
                    "fontWeight": "bold"
                },
                "subtextStyle": {
                    "color": "#ccc",
                    "fontSize": 14
                }
            },
            "backgroundColor": "#1a1a2e",
            "textStyle": {
                "color": "#fff"
            },
            "charts": {}
        }
        
        # 为每种图表类型生成配置
        chart_configs = {}
        
        if 'pie' in charts_data:
            chart_configs['pie'] = self.generate_pie_chart(
                charts_data['pie'], 
                title="数据分布分析",
                subtitle="各类型数据占比"
            )
        
        if 'bar' in charts_data:
            chart_configs['bar'] = self.generate_bar_chart(
                charts_data['bar'],
                title="数据统计对比",
                subtitle="各类别数据量对比"
            )
        
        if 'line' in charts_data:
            chart_configs['line'] = self.generate_line_chart(
                charts_data['line'],
                title="数据趋势分析",
                subtitle="数据变化趋势"
            )
        
        if 'heatmap' in charts_data:
            chart_configs['heatmap'] = self.generate_heatmap_chart(
                charts_data['heatmap'],
                title="数据热力分析",
                subtitle="数据密度分布"
            )
        
        dashboard_config['charts'] = chart_configs
        
        return dashboard_config
    
    def save_chart_config(self, config: Dict[str, Any], filename: str, 
                         output_dir: str = "static/charts") -> str:
        """保存图表配置到JSON文件"""
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if not filename.endswith('.json'):
            filename += f"_{timestamp}.json"
        else:
            filename = filename.replace('.json', f"_{timestamp}.json")
        
        filepath = os.path.join(output_dir, filename)
        
        # 保存配置
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        
        return filepath
    
    def get_chart_html_template(self, chart_id: str, config_key: str = "config") -> str:
        """获取图表HTML模板"""
        
        template = f"""
        <div id="{chart_id}" style="width: 100%; height: 400px;"></div>
        <script>
            // 初始化图表
            var chart_{chart_id.replace('-', '_')} = echarts.init(document.getElementById('{chart_id}'));
            
            // 图表配置
            var {config_key} = {{
                // 图表配置将由后端提供
            }};
            
            // 设置配置并渲染
            chart_{chart_id.replace('-', '_')}.setOption({config_key});
            
            // 响应式处理
            window.addEventListener('resize', function() {{
                chart_{chart_id.replace('-', '_')}.resize();
            }});
        </script>
        """
        
        return template


def get_echarts_tool() -> EChartsReportTool:
    """获取ECharts报表工具实例"""
    return EChartsReportTool()


if __name__ == "__main__":
    # 测试代码
    tool = EChartsReportTool()
    
    # 测试饼图数据
    pie_data = [
        {"name": "分类A", "value": 335},
        {"name": "分类B", "value": 310},
        {"name": "分类C", "value": 234},
        {"name": "分类D", "value": 135},
        {"name": "分类E", "value": 1548}
    ]
    
    pie_config = tool.generate_pie_chart(pie_data, "测试饼图")
    print("饼图配置生成成功")
    
    # 测试柱状图数据
    bar_data = [
        {"name": "周一", "value": 120},
        {"name": "周二", "value": 200},
        {"name": "周三", "value": 150},
        {"name": "周四", "value": 80},
        {"name": "周五", "value": 70},
        {"name": "周六", "value": 110},
        {"name": "周日", "value": 130}
    ]
    
    bar_config = tool.generate_bar_chart(bar_data, "测试柱状图")
    print("柱状图配置生成成功")
    
    # 测试折线图数据
    line_data = [
        {"date": "2023-01", "value": 120},
        {"date": "2023-02", "value": 200},
        {"date": "2023-03", "value": 150},
        {"date": "2023-04", "value": 80},
        {"date": "2023-05", "value": 70},
        {"date": "2023-06", "value": 110}
    ]
    
    line_config = tool.generate_line_chart(line_data, "测试折线图")
    print("折线图配置生成成功")