// 中国地图数据
(function (root, factory) {
    if (typeof define === 'function' && define.amd) {
        // AMD
        define(['exports', 'echarts'], factory);
    } else if (typeof exports === 'object' && typeof exports.nodeName !== 'string') {
        // CommonJS
        factory(exports, require('echarts'));
    } else {
        // Browser globals
        factory({}, root.echarts);
    }
}(this, function (exports, echarts) {
    var data = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": { "name": "北京", "adcode": 110000 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[116.4074, 39.9042], [116.4074, 39.9142], [116.4174, 39.9142], [116.4174, 39.9042], [116.4074, 39.9042]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "上海", "adcode": 310000 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[121.4737, 31.2304], [121.4737, 31.2404], [121.4837, 31.2404], [121.4837, 31.2304], [121.4737, 31.2304]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "广州", "adcode": 440100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[113.2644, 23.1291], [113.2644, 23.1391], [113.2744, 23.1391], [113.2744, 23.1291], [113.2644, 23.1291]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "深圳", "adcode": 440300 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[114.0579, 22.5431], [114.0579, 22.5531], [114.0679, 22.5531], [114.0679, 22.5431], [114.0579, 22.5431]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "成都", "adcode": 510100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[104.0668, 30.5728], [104.0668, 30.5828], [104.0768, 30.5828], [104.0768, 30.5728], [104.0668, 30.5728]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "杭州", "adcode": 330100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[120.1551, 30.2741], [120.1551, 30.2841], [120.1651, 30.2841], [120.1651, 30.2741], [120.1551, 30.2741]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "重庆", "adcode": 500000 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[106.5516, 29.5630], [106.5516, 29.5730], [106.5616, 29.5730], [106.5616, 29.5630], [106.5516, 29.5630]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "西安", "adcode": 610100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[108.9398, 34.3416], [108.9398, 34.3516], [108.9498, 34.3516], [108.9498, 34.3416], [108.9398, 34.3416]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "南京", "adcode": 320100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[118.7969, 32.0603], [118.7969, 32.0703], [118.8069, 32.0703], [118.8069, 32.0603], [118.7969, 32.0603]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "武汉", "adcode": 420100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[114.3054, 30.5931], [114.3054, 30.6031], [114.3154, 30.6031], [114.3154, 30.5931], [114.3054, 30.5931]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "天津", "adcode": 120000 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[117.1901, 39.1189], [117.1901, 39.1289], [117.2001, 39.1289], [117.2001, 39.1189], [117.1901, 39.1189]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "苏州", "adcode": 320500 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[120.5853, 31.2989], [120.5853, 31.3089], [120.5953, 31.3089], [120.5953, 31.2989], [120.5853, 31.2989]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "长沙", "adcode": 430100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[112.9388, 28.2282], [112.9388, 28.2382], [112.9488, 28.2382], [112.9488, 28.2282], [112.9388, 28.2282]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "青岛", "adcode": 370200 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[120.3826, 36.0671], [120.3826, 36.0771], [120.3926, 36.0771], [120.3926, 36.0671], [120.3826, 36.0671]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "郑州", "adcode": 410100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[113.6254, 34.7466], [113.6254, 34.7566], [113.6354, 34.7566], [113.6354, 34.7466], [113.6254, 34.7466]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "大连", "adcode": 210200 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[121.6147, 38.9140], [121.6147, 38.9240], [121.6247, 38.9240], [121.6247, 38.9140], [121.6147, 38.9140]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "济南", "adcode": 370100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[117.0009, 36.6758], [117.0009, 36.6858], [117.0109, 36.6858], [117.0109, 36.6758], [117.0009, 36.6758]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "沈阳", "adcode": 210100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[123.4328, 41.8045], [123.4328, 41.8145], [123.4428, 41.8145], [123.4428, 41.8045], [123.4328, 41.8045]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "厦门", "adcode": 350200 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[118.1102, 24.4905], [118.1102, 24.5005], [118.1202, 24.5005], [118.1202, 24.4905], [118.1102, 24.4905]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "昆明", "adcode": 530100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[102.8329, 24.8801], [102.8329, 24.8901], [102.8429, 24.8901], [102.8429, 24.8801], [102.8329, 24.8801]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "合肥", "adcode": 340100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[117.2272, 31.8206], [117.2272, 31.8306], [117.2372, 31.8306], [117.2372, 31.8206], [117.2272, 31.8206]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "福州", "adcode": 350100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[119.2965, 26.0745], [119.2965, 26.0845], [119.3065, 26.0845], [119.3065, 26.0745], [119.2965, 26.0745]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "宁波", "adcode": 330200 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[121.5440, 29.8683], [121.5440, 29.8783], [121.5540, 29.8783], [121.5540, 29.8683], [121.5440, 29.8683]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "南昌", "adcode": 360100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[115.8581, 28.6832], [115.8581, 28.6932], [115.8681, 28.6932], [115.8681, 28.6832], [115.8581, 28.6832]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "石家庄", "adcode": 130100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[114.5149, 38.0423], [114.5149, 38.0523], [114.5249, 38.0523], [114.5249, 38.0423], [114.5149, 38.0423]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "太原", "adcode": 140100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[112.5489, 37.8706], [112.5489, 37.8806], [112.5589, 37.8806], [112.5589, 37.8706], [112.5489, 37.8706]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "哈尔滨", "adcode": 230100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[126.5349, 45.8038], [126.5349, 45.8138], [126.5449, 45.8138], [126.5449, 45.8038], [126.5349, 45.8038]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "长春", "adcode": 220100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[125.3245, 43.8868], [125.3245, 43.8968], [125.3345, 43.8968], [125.3345, 43.8868], [125.3245, 43.8868]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "呼和浩特", "adcode": 150100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[111.7519, 40.8414], [111.7519, 40.8514], [111.7619, 40.8514], [111.7619, 40.8414], [111.7519, 40.8414]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "乌鲁木齐", "adcode": 650100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[87.6177, 43.7928], [87.6177, 43.8028], [87.6277, 43.8028], [87.6277, 43.7928], [87.6177, 43.7928]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "兰州", "adcode": 620100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[103.8236, 36.0581], [103.8236, 36.0681], [103.8336, 36.0681], [103.8336, 36.0581], [103.8236, 36.0581]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "银川", "adcode": 640100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[106.2309, 38.4872], [106.2309, 38.4972], [106.2409, 38.4972], [106.2409, 38.4872], [106.2309, 38.4872]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "西宁", "adcode": 630100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[101.7782, 36.6171], [101.7782, 36.6271], [101.7882, 36.6271], [101.7882, 36.6171], [101.7782, 36.6171]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "拉萨", "adcode": 540100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[91.1322, 29.6544], [91.1322, 29.6644], [91.1422, 29.6644], [91.1422, 29.6544], [91.1322, 29.6544]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "贵阳", "adcode": 520100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[106.7135, 26.5783], [106.7135, 26.5883], [106.7235, 26.5883], [106.7235, 26.5783], [106.7135, 26.5783]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "海口", "adcode": 460100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[110.1983, 20.0442], [110.1983, 20.0542], [110.2083, 20.0542], [110.2083, 20.0442], [110.1983, 20.0442]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "南宁", "adcode": 450100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[108.3669, 22.8174], [108.3669, 22.8274], [108.3769, 22.8274], [108.3769, 22.8174], [108.3669, 22.8174]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "海口", "adcode": 460100 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[110.1983, 20.0442], [110.1983, 20.0542], [110.2083, 20.0542], [110.2083, 20.0442], [110.1983, 20.0442]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "三亚", "adcode": 460200 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[109.5122, 18.2528], [109.5122, 18.2628], [109.5222, 18.2628], [109.5222, 18.2528], [109.5122, 18.2528]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "台北", "adcode": 710000 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[121.5201, 25.0304], [121.5201, 25.0404], [121.5301, 25.0404], [121.5301, 25.0304], [121.5201, 25.0304]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "香港", "adcode": 810000 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[114.1734, 22.3208], [114.1734, 22.3308], [114.1834, 22.3308], [114.1834, 22.3208], [114.1734, 22.3208]]]
                }
            },
            {
                "type": "Feature",
                "properties": { "name": "澳门", "adcode": 820000 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[113.5430, 22.1868], [113.5430, 22.1968], [113.5530, 22.1968], [113.5530, 22.1868], [113.5430, 22.1868]]]
                }
            }
        ]
    };
    
    echarts.registerMap('china', data);
    exports.default = data;
}));