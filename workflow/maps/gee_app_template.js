// CONFIG
var ROOT = 'projects/ee-gsingh/assets/RECOVER/';
var STATS = __STATS_JSON__;

var CONDITION_NAMES = ['Near-natural', 'Indeterminate', 'Severely degraded'];
var CONDITION_COLORS = ['#0F4D3A', '#BDBDBD', '#C2802B'];
var GROUP_NAMES = [
  'GPP and height increased',
  'Only GPP increased',
  'Only height increased',
  'Invaded candidate',
  'No significant trend',
  'Decline'
];
var GROUP_COLORS = [
  '#08306B', '#2171B5', '#6BAED6', '#9E4FA5', '#D9D9D9', '#B2182B'
];
var TRAJECTORY_NAMES = [
  'GPP and short-vegetation height both increasing',
  'GPP increasing; height has no significant trend',
  'Height increasing; GPP has no significant trend',
  'No significant trend in GPP or height',
  'GPP decreasing',
  'Short-vegetation height decreasing',
  'GPP and short-vegetation height both decreasing'
];
var LAYER_NAMES = [
  'Condition class 2022',
  'Degree of regeneration (DoR) 2022, raw',
  'Trajectory group 2000–2022',
  'GPP trend (Theil–Sen slope)',
  'Height trend (Theil–Sen slope)',
  'DoR 2022, rescaled for display'
];
var DEFAULT_LAYER = 0;   // condition class: the only value comparable between bioregions

// DATA
var conditionBands = [
  'dor', 'dor_lo', 'dor_hi', 'dor_threshold', 'condition_index'
];
var condition = ee.Image(ROOT + 'condition_2022')
  .select([0, 1, 2, 3, 4])
  .rename(conditionBands)
  .multiply(ee.Image.constant([0.0001, 0.0001, 0.0001, 0.0001, 0.0001]))
  .rename(conditionBands);

var classes = ee.Image(ROOT + 'classes_2022')
  .select([0, 1, 2])
  .rename(['condition_class', 'trajectory_group', 'traj_class']);

var trendBands = ['gpp_slope', 'svh_slope', 'gpp_p', 'svh_p'];
var trends = ee.Image(ROOT + 'trends_2000_2022')
  .select([0, 1, 2, 3])
  .rename(trendBands)
  .multiply(ee.Image.constant([0.01, 0.001, 0.0001, 0.0001]))
  .rename(trendBands);

var bio = ee.Image(ROOT + 'bioregions_30m')
  .select([0]).rename(['bioregion']);

var gppCollection = ee.ImageCollection(
  'projects/global-pasture-watch/assets/ggpp-30m/v1/ugpp_m'
).select('gc_m2');
var heightCollection = ee.ImageCollection(
  'projects/global-pasture-watch/assets/gsvh-30m/v1/short-veg-height_m'
).select('height');

var gppImages = [];
var heightImages = [];
var year;
for (year = 2000; year <= 2022; year++) {
  var annualGpp = gppCollection
    .filter(ee.Filter.calendarRange(year, year, 'year'))
    .sum().rename('G' + year);
  var annualHeight = heightCollection
    .filter(ee.Filter.calendarRange(year, year, 'year'))
    .mosaic().multiply(0.1).rename('S' + year);
  gppImages.push(annualGpp);
  heightImages.push(annualHeight);
}
var gppAnnual = ee.Image.cat(gppImages);
var heightAnnual = ee.Image.cat(heightImages);

var pixelStack = condition
  .select(['dor', 'dor_lo', 'dor_hi', 'dor_threshold'])
  .addBands(classes)
  .addBands(trends)
  .addBands(bio)
  .addBands(gppAnnual)
  .addBands(heightAnnual);

// STATS
var biomeNames = Object.keys(STATS.biome).filter(function(name) {
  return name !== 'other';
}).sort();

var bioregionIds = Object.keys(STATS.bioregion).filter(function(id) {
  return id !== '0';
}).sort(function(a, b) {
  var nameA = STATS.bioregion[a].name || a;
  var nameB = STATS.bioregion[b].name || b;
  return nameA.localeCompare(nameB);
});

function idsForBiome(name) {
  return bioregionIds.filter(function(id) {
    return STATS.bioregion[id].biome === name;
  });
}

function isReported(record, id) {
  if (record.reported === false) {
    return false;
  }
  var skipped = STATS.skip || [];
  for (var i = 0; i < skipped.length; i++) {
    if (id !== null && String(skipped[i]) === String(id)) {
      return false;
    }
  }
  return true;
}

// STYLE
var STYLE = {
  h1: {
    fontSize: '20px', fontWeight: 'bold', color: '#1F2A2E',
    margin: '0 0 8px 0'
  },
  h2: {
    fontSize: '14px', fontWeight: 'bold', color: '#1F2A2E',
    margin: '8px 0'
  },
  label: {
    fontSize: '12px', color: '#1F2A2E', margin: '4px 0',
    whiteSpace: 'normal'
  },
  muted: {
    fontSize: '11px', color: '#5F6B6D', margin: '4px 0',
    whiteSpace: 'normal'
  },
  section: {
    fontSize: '11px', fontWeight: 'bold', color: '#5F6B6D',
    margin: '20px 0 8px 0'
  },
  card: {
    backgroundColor: '#F4F6F5', border: '1px solid #E3E7E5',
    padding: '8px', margin: '3px', stretch: 'horizontal'
  }
};
var CHART_FONT = 'Arial';

// HELPERS
function definedNumber(value) {
  return typeof value === 'number' && isFinite(value);
}

function fixed(value, digits) {
  return definedNumber(value) ? value.toFixed(digits) : '—';
}

function numberWithCommas(value, digits) {
  if (!definedNumber(value)) {
    return '—';
  }
  var parts = value.toFixed(digits).split('.');
  parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  return parts.join('.');
}

function formatArea(value) {
  if (!definedNumber(value)) {
    return '—';
  }
  return value >= 1000 ?
    numberWithCommas(value / 1000, 2) + ' Mha' :
    numberWithCommas(value, value > 0 && value < 10 ? 1 : 0) + ' kha';
}

function signed(value, digits) {
  if (!definedNumber(value)) {
    return '—';
  }
  return (value > 0 ? '+' : '') + value.toFixed(digits);
}

function percent(value) {
  return definedNumber(value) ? value.toFixed(1) + '%' : '—';
}

function pLabel(v) {
  if (!definedNumber(v)) {
    return 'p unavailable';
  }
  return v < 0.001 ? 'p < 0.001' : 'p = ' + v.toFixed(3);
}

function label(text, style) {
  return ui.Label({value: text, style: style || STYLE.label});
}

function section(text) {
  return label(text.toUpperCase(), STYLE.section);
}

function pill(text, color) {
  return ui.Label({
    value: text,
    style: {
      fontSize: '12px',
      fontWeight: 'bold',
      color: '#1F2A2E',
      backgroundColor: '#F4F6F5',
      border: '2px solid ' + color,
      padding: '6px 8px',
      margin: '5px 0',
      whiteSpace: 'normal'
    }
  });
}

function kpiCard(value, title) {
  return ui.Panel({
    widgets: [
      label(value, {
        fontSize: '20px', fontWeight: 'bold', color: '#0F4D3A',
        margin: '0 0 5px 0'
      }),
      label(title, STYLE.muted)
    ],
    layout: ui.Panel.Layout.flow('vertical'),
    style: STYLE.card
  });
}

function dataTable(columns, values) {
  return {
    cols: columns.map(function(column) {
      var result = {};
      Object.keys(column).forEach(function(key) {
        result[key] = column[key];
      });
      if (column.role) {
        result.role = column.role;
        result.p = {role: column.role};
      }
      return result;
    }),
    rows: values.map(function(row) {
      return {
        c: row.map(function(value) {
          return {v: typeof value === 'undefined' ? null : value};
        })
      };
    })
  };
}

function chart(table, type, options, height) {
  var widget = ui.Chart(table).setChartType(type).setOptions(options);
  widget.style().set({
    height: height + 'px',
    stretch: 'horizontal',
    margin: '6px 0',
    backgroundColor: '#FFFFFF'
  });
  return widget;
}

function categoricalLegend(names, colors) {
  var panel = ui.Panel({style: {margin: '6px 0'}});
  names.forEach(function(name, i) {
    panel.add(ui.Panel({
      widgets: [
        ui.Label('', {
          backgroundColor: colors[i], padding: '6px',
          margin: '4px 8px 4px 0'
        }),
        label(name, STYLE.muted)
      ],
      layout: ui.Panel.Layout.flow('horizontal')
    }));
  });
  return panel;
}

function continuousLegend(palette, ticks, units) {
  var panel = ui.Panel({style: {margin: '6px 0', stretch: 'horizontal'}});
  panel.add(ui.Thumbnail({
    image: ee.Image.pixelLonLat().select('longitude')
      .visualize({min: 0, max: 1, palette: palette}),
    params: {
      region: ee.Geometry.Rectangle([0, 0, 1, 0.045]),
      dimensions: '310x14',
      format: 'png'
    },
    style: {stretch: 'horizontal', height: '14px', margin: '4px 0'}
  }));
  panel.add(ui.Panel({
    widgets: [
      label(ticks[0], {
        fontSize: '11px', color: '#5F6B6D',
        stretch: 'horizontal', textAlign: 'left', margin: '0'
      }),
      label(ticks[1], {
        fontSize: '11px', color: '#5F6B6D',
        stretch: 'horizontal', textAlign: 'center', margin: '0'
      }),
      label(ticks[2], {
        fontSize: '11px', color: '#5F6B6D',
        stretch: 'horizontal', textAlign: 'right', margin: '0'
      })
    ],
    layout: ui.Panel.Layout.flow('horizontal'),
    style: {stretch: 'horizontal'}
  }));
  panel.add(label(units, STYLE.muted));
  return panel;
}

function conditionChart(record) {
  var columns = [{id: 'region', label: 'Region', type: 'string'}];
  var row = [''];
  CONDITION_NAMES.forEach(function(name, i) {
    columns.push({id: 'class' + i, label: name, type: 'number'});
    columns.push({type: 'string', role: 'tooltip'});
    var share = record.cls_pct ? record.cls_pct[i] : null;
    var area = record.cls_kha ? record.cls_kha[i] : null;
    row.push(definedNumber(share) ? share : null);
    row.push(name + ': ' + percent(share) + ' · ' + formatArea(area));
  });
  return chart(dataTable(columns, [row]), 'BarChart', {
    title: 'Condition in 2022',
    fontName: CHART_FONT,
    fontSize: 11,
    colors: CONDITION_COLORS,
    backgroundColor: '#FFFFFF',
    isStacked: 'percent',
    bar: {groupWidth: '55%'},
    legend: {position: 'bottom', maxLines: 3, textStyle: {fontSize: 10}},
    chartArea: {left: 12, top: 32, width: '91%', height: 48},
    hAxis: {
      minValue: 0, maxValue: 1, format: 'percent',
      ticks: [0, 0.5, 1], gridlines: {color: '#EDF0EE'}
    },
    vAxis: {textPosition: 'none'}
  }, 160);
}

function distributionChart(record) {
  var values = [];
  var histogram = record.dor_hist || [];
  var threshold = record.thr;
  var active = filterActive();
  for (var i = 0; i < 20; i++) {
    var lower = i / 20;
    var upper = (i + 1) / 20;
    var color = '#688B7B';
    if (definedNumber(threshold)) {
      color = upper <= threshold ? '#C2802B' :
        lower >= threshold ? '#0F4D3A' : '#BDBDBD';
    }
    if (active && (upper <= dorRange.lo || lower >= dorRange.hi)) {
      color = '#E3E7E5';
    }
    values.push([
      (lower + upper) / 2,
      null,
      definedNumber(histogram[i]) ? histogram[i] : null,
      'color: ' + color,
      lower.toFixed(2) + '–' + upper.toFixed(2) + ': ' +
        numberWithCommas(histogram[i], 0) + ' pixels'
    ]);
  }
  // Filter bounds drawn as vertical lines (domain annotations: the column right after the x column).
  if (active) {
    values.push([dorRange.lo, dorRange.lo.toFixed(2), null, null, null]);
    values.push([dorRange.hi, dorRange.hi.toFixed(2), null, null, null]);
  }
  return chart(dataTable([
    {label: 'DoR', type: 'number'},
    {type: 'string', role: 'annotation'},
    {label: 'Pixels', type: 'number'},
    {type: 'string', role: 'style'},
    {type: 'string', role: 'tooltip'}
  ], values), 'ColumnChart', {
    title: 'Degree of regeneration',
    annotations: {
      style: 'line',
      stem: {color: '#1F2A2E'},
      textStyle: {fontSize: 10, color: '#1F2A2E'}
    },
    fontName: CHART_FONT,
    fontSize: 11,
    legend: {position: 'none'},
    backgroundColor: '#FFFFFF',
    chartArea: {left: 54, top: 35, width: '78%', height: '65%'},
    bar: {groupWidth: '94%'},
    hAxis: {
      title: 'DoR', viewWindow: {min: 0, max: 1},
      ticks: [0, 0.25, 0.5, 0.75, 1],
      gridlines: {color: 'transparent'}
    },
    vAxis: {
      title: 'Pixels', minValue: 0, format: 'short',
      gridlines: {color: '#EDF0EE'}
    }
  }, 210);
}

function trajectoryChart(record) {
  var shortNames = [
    'GPP + height ↑', 'GPP only ↑', 'Height only ↑',
    'Invaded candidate', 'No sig. trend', 'Decline'
  ];
  var values = GROUP_NAMES.map(function(name, i) {
    var area = record.grp_kha ? record.grp_kha[i] : null;
    return [
      shortNames[i], definedNumber(area) ? area : null,
      'color: ' + GROUP_COLORS[i],
      name + ': ' + formatArea(area)
    ];
  });
  return chart(dataTable([
    {label: 'Trajectory', type: 'string'},
    {label: 'Area (kha)', type: 'number'},
    {type: 'string', role: 'style'},
    {type: 'string', role: 'tooltip'}
  ], values), 'BarChart', {
    title: 'Vegetation trajectory · 2000–2022',
    fontName: CHART_FONT,
    fontSize: 10,
    legend: {position: 'none'},
    backgroundColor: '#FFFFFF',
    chartArea: {left: 112, top: 36, width: '62%', height: '68%'},
    hAxis: {
      title: 'Thousand hectares', minValue: 0, format: 'short',
      gridlines: {color: '#EDF0EE'}
    },
    vAxis: {textStyle: {fontSize: 10}},
    bar: {groupWidth: '65%'}
  }, 260);
}

function median(values) {
  if (!values.length) {
    return null;
  }
  var sorted = values.slice().sort(function(a, b) {
    return a - b;
  });
  var mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ?
    sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function theilSen(values) {
  var points = [];
  var slopes = [];
  var i;
  var j;
  for (i = 0; i < values.length; i++) {
    if (definedNumber(values[i])) {
      points.push({t: i, y: values[i]});
    }
  }
  if (points.length < 2) {
    return null;
  }
  for (i = 0; i < points.length; i++) {
    for (j = i + 1; j < points.length; j++) {
      slopes.push(
        (points[j].y - points[i].y) / (points[j].t - points[i].t)
      );
    }
  }
  var slope = median(slopes);
  var intercept = median(points.map(function(point) {
    return point.y - slope * point.t;
  }));
  return {
    slope: slope,
    intercept: intercept,
    first: points[0].t,
    last: points[points.length - 1].t
  };
}

function timeSeriesPanel(result, prefix, title, observedColor, trendColor, p) {
  var values = [];
  var rows = [];
  var i;
  for (i = 0; i < 23; i++) {
    var value = result[prefix + (2000 + i)];
    values.push(definedNumber(value) ? value : null);
  }
  var fit = theilSen(values);
  for (i = 0; i < values.length; i++) {
    rows.push([
      2000 + i,
      values[i],
      fit && i >= fit.first && i <= fit.last ?
        fit.intercept + fit.slope * i : null
    ]);
  }
  var panel = ui.Panel({style: {stretch: 'horizontal', margin: '8px 0'}});
  panel.add(label(title, STYLE.h2));
  if (!values.some(definedNumber)) {
    panel.add(label('No annual observations at this location.', STYLE.muted));
    return panel;
  }
  var subtitle = fit ?
    'Theil–Sen slope ' + signed(fit.slope, prefix === 'G' ? 2 : 3) +
      (prefix === 'G' ? ' g C m⁻² yr⁻¹ per yr' : ' m per yr') :
    'Too few observations to estimate a trend';
  subtitle += ' · Mann–Kendall ' + pLabel(p);
  panel.add(label(subtitle, STYLE.muted));
  panel.add(chart(dataTable([
    {label: 'Year', type: 'number'},
    {label: 'Observed', type: 'number'},
    {label: 'Theil–Sen', type: 'number'}
  ], rows), 'LineChart', {
    fontName: CHART_FONT,
    fontSize: 11,
    backgroundColor: '#FFFFFF',
    legend: {position: 'bottom', textStyle: {fontSize: 10}},
    chartArea: {left: 58, top: 12, width: '78%', height: '70%'},
    hAxis: {
      format: '####',
      ticks: [2000, 2005, 2010, 2015, 2022],
      viewWindow: {min: 1999.5, max: 2022.5},
      gridlines: {color: '#F1F3F2'}
    },
    vAxis: {gridlines: {color: '#EDF0EE'}},
    interpolateNulls: false,
    series: {
      0: {color: observedColor, lineWidth: 1, pointSize: 3},
      1: {
        color: trendColor, lineWidth: 2, pointSize: 0,
        lineDashStyle: [4, 4]
      }
    }
  }, 220));
  return panel;
}

// MAP LAYERS
ui.root.clear();
var Map = ui.Map();
Map.style().set('cursor', 'crosshair');
Map.setOptions('Muted', {
  Muted: [
    {featureType: 'all', stylers: [{saturation: -90}, {lightness: 12}]},
    {featureType: 'landscape', stylers: [{color: '#F0F2EF'}]},
    {featureType: 'water', stylers: [{color: '#D5E1E4'}]},
    {featureType: 'poi', stylers: [{visibility: 'off'}]},
    {
      featureType: 'road', elementType: 'geometry',
      stylers: [{color: '#FFFFFF'}, {lightness: 15}]
    },
    {
      featureType: 'road', elementType: 'labels',
      stylers: [{saturation: -100}, {lightness: 35}]
    },
    {
      featureType: 'administrative', elementType: 'geometry',
      stylers: [{color: '#B8C1BC'}]
    },
    {
      featureType: 'all', elementType: 'labels.text.fill',
      stylers: [{color: '#77817D'}]
    },
    {
      featureType: 'all', elementType: 'labels.text.stroke',
      stylers: [{color: '#F6F7F5'}]
    }
  ]
}, ['Muted', 'SATELLITE', 'HYBRID']);
Map.setControlVisibility({
  all: false, zoomControl: true, mapTypeControl: true, scaleControl: true,
  layerList: true
});
Map.setCenter(25, -29, 6);

var layerDefinitions = {};
layerDefinitions[LAYER_NAMES[0]] = {
  image: classes.select('condition_class'),
  vis: {min: 1, max: 3, palette: CONDITION_COLORS},
  names: CONDITION_NAMES, colors: CONDITION_COLORS
};
layerDefinitions[LAYER_NAMES[1]] = {
  image: condition.select('dor'),
  vis: {min: 0.3, max: 0.7, palette: ['#C2802B', '#F5F5F5', '#0F4D3A']},
  ticks: ['0.30', '0.50', '0.70'],
  units: 'Lower regeneration → higher regeneration; colours clip at 0.30 and 0.70.'
};
layerDefinitions[LAYER_NAMES[2]] = {
  image: classes.select('trajectory_group'),
  vis: {min: 1, max: 6, palette: GROUP_COLORS},
  names: GROUP_NAMES, colors: GROUP_COLORS
};
layerDefinitions[LAYER_NAMES[3]] = {
  image: trends.select('gpp_slope'),
  vis: {min: -10, max: 10, palette: ['#A6611A', '#F5F5F5', '#2166AC']},
  ticks: ['−10', '0', '+10'],
  units: 'GPP change · g C m⁻² yr⁻¹ per year'
};
layerDefinitions[LAYER_NAMES[5]] = {
  image: condition.select('condition_index'),
  vis: {min: 0.1, max: 0.9, palette: ['#C2802B', '#F5F5F5', '#0F4D3A']},
  ticks: ['0.10', '0.50', '0.90'],
  units: 'DoR rescaled to 0–1 for display (monotone spline, Supplementary Note S3). Neither raw nor ' +
    'rescaled DoR is comparable between bioregions; compare condition classes. The classes and ' +
    'statistics use the raw DoR.'
};
layerDefinitions[LAYER_NAMES[4]] = {
  image: trends.select('svh_slope'),
  vis: {min: -0.02, max: 0.02, palette: ['#A6611A', '#F5F5F5', '#2166AC']},
  ticks: ['−0.020', '0', '+0.020'],
  units: 'Short-vegetation height change · m per year'
};

// Three levels of detail. Zoomed far out: 25 km hexagons (table asset hex_25km, workflow/maps/hex_layers.py);
// zoomed part-way in: ~2.7 km cells (asset agg_2p7km, workflow/maps/agg_layers.py); zoomed in: 30 m pixels.
// Summaries show the most common class for class layers and the mean for continuous ones; cells and hexagons
// with less old-field land are fainter.
var GRID_ZOOM = 8;
var FINE_ZOOM = 11;
var AGG_KM = '2.7 km';
var HEX_KM = '25 km';
function levelForZoom(zoom) {
  return zoom >= FINE_ZOOM ? 'fine' : zoom >= GRID_ZOOM ? 'grid' : 'hex';
}
var agg = ee.Image(ROOT + 'agg_2p7km').rename([
  'of', 'c1', 'c2', 'c3', 'dor', 'g1', 'g2', 'g3', 'g4', 'g5', 'g6', 'gpp', 'svh', 'ci'
]);
var aggAlpha = agg.select('of').divide(0.08).clamp(0.3, 1);
function dominant(bandNames) {
  return agg.select(bandNames).toArray().arrayArgmax().arrayGet(0).add(1)
    .updateMask(agg.select(bandNames[0]).mask());
}
layerDefinitions[LAYER_NAMES[0]].grid = dominant(['c1', 'c2', 'c3']);
layerDefinitions[LAYER_NAMES[1]].grid = agg.select('dor');
layerDefinitions[LAYER_NAMES[2]].grid = dominant(['g1', 'g2', 'g3', 'g4', 'g5', 'g6']);
layerDefinitions[LAYER_NAMES[3]].grid = agg.select('gpp');
layerDefinitions[LAYER_NAMES[4]].grid = agg.select('svh');
layerDefinitions[LAYER_NAMES[5]].grid = agg.select('ci');

var hexes = ee.FeatureCollection(ROOT + 'hex_25km');
function hexImage(property) {
  return hexes.filter(ee.Filter.gt(property, -9000))
    .reduceToImage([property], ee.Reducer.first()).rename(property);
}
var hexAlpha = hexImage('of_pct').divide(4).clamp(0.3, 1);
var hexEdges = ee.Image().byte().paint(hexes, 1, 1)
  .visualize({palette: ['FFFFFF'], opacity: 0.8});
layerDefinitions[LAYER_NAMES[0]].hex = hexImage('cls_dom');
layerDefinitions[LAYER_NAMES[1]].hex = hexImage('dor');
layerDefinitions[LAYER_NAMES[2]].hex = hexImage('grp_dom');
layerDefinitions[LAYER_NAMES[3]].hex = hexImage('gpp');
layerDefinitions[LAYER_NAMES[4]].hex = hexImage('svh');
layerDefinitions[LAYER_NAMES[5]].hex = hexImage('ci');

// DoR filter, set from the region summary: map layers keep only pixels (or cells and hexagons, by their mean
// DoR) whose DoR lies in [lo, hi]. Inactive at 0-1.
var dorRange = {lo: 0, hi: 1};
function filterActive() {
  return dorRange.lo > 0 || dorRange.hi < 1;
}
var DOR_BY_LEVEL = {
  fine: condition.select('dor'),
  grid: agg.select('dor'),
  hex: hexImage('dor')
};
function dorMask(level) {
  var dor = DOR_BY_LEVEL[level];
  return dor.gte(dorRange.lo).and(dor.lte(dorRange.hi));
}

var emptyImage = ee.Image(0).selfMask();
var bioFilled = bio.unmask(0);
var outlines = bioFilled
  .neq(bioFilled.focalMax(1, 'square', 'pixels')).selfMask();
var outlineLayer = ui.Map.Layer(
  outlines, {palette: ['#44534C']}, 'Bioregion outlines', false, 0.65
);
var regionLayer = ui.Map.Layer(
  emptyImage, {}, 'Selected region', false, 1
);
var markerLayer = ui.Map.Layer(
  emptyImage, {}, 'Selected pixel', false, 1
);
// Data layers, bottom to top; users switch them and set opacity in the map's Layers menu.
var dataLayers = [];
var currentLevel = levelForZoom(6);
function layerFor(i, level, shown, opacity) {
  var definition = layerDefinitions[LAYER_NAMES[i]];
  var image;
  if (level === 'fine') {
    image = definition.image;
    if (filterActive()) {
      image = image.updateMask(dorMask('fine'));
    }
    return ui.Map.Layer(image, definition.vis, LAYER_NAMES[i], shown, opacity);
  }
  image = level === 'grid' ?
    definition.grid.visualize(definition.vis).updateMask(aggAlpha) :
    definition.hex.visualize(definition.vis).updateMask(hexAlpha);
  if (filterActive()) {
    image = image.updateMask(dorMask(level));
  }
  if (level === 'hex') {
    image = image.blend(hexEdges.updateMask(image.select(0).mask()));
  }
  return ui.Map.Layer(image, {}, LAYER_NAMES[i], shown, opacity);
}
[3, 4, 1, 2, 0, 5].forEach(function(i) {
  var layer = layerFor(i, currentLevel, i === DEFAULT_LAYER, 0.9);
  dataLayers.push({index: i, layer: layer});
  Map.layers().add(layer);
});
// Replace each data layer for the current level and DoR filter; keep the user's on/off and opacity.
function rebuildLayers() {
  dataLayers.forEach(function(entry) {
    var position = Map.layers().indexOf(entry.layer);
    var next = layerFor(
      entry.index, currentLevel, entry.layer.getShown(), entry.layer.getOpacity()
    );
    Map.layers().set(position, next);
    entry.layer = next;
  });
}

var zoomNote = ui.Label({
  value: '',
  style: {
    position: 'bottom-left', fontSize: '11px', color: '#1F2A2E',
    backgroundColor: 'rgba(255,255,255,0.85)', padding: '4px 8px', margin: '0'
  }
});
function setZoomNote() {
  var text = currentLevel === 'fine' ? 'Showing 30 m pixels' :
    currentLevel === 'grid' ?
      'Showing ' + AGG_KM + ' cells · zoom in for 30 m pixels' :
      'Showing ' + HEX_KM + ' hexagons · zoom in for finer detail';
  if (filterActive()) {
    text += ' · DoR filter ' + dorRange.lo.toFixed(2) + '–' + dorRange.hi.toFixed(2);
  }
  zoomNote.setValue(text);
}
function applyZoom(zoom) {
  var level = levelForZoom(zoom);
  if (level === currentLevel) {
    return;
  }
  currentLevel = level;
  rebuildLayers();
  setZoomNote();
}
Map.onChangeZoom(applyZoom);
setZoomNote();
Map.layers().add(outlineLayer);
Map.layers().add(regionLayer);
Map.layers().add(markerLayer);

function highlightRegion(ids) {
  if (!ids || !ids.length) {
    regionLayer.setShown(false);
    return;
  }
  var numericIds = ids.map(function(id) { return Number(id); });
  var ones = ids.map(function() { return 1; });
  var selected = bio.remap(numericIds, ones, 0).unmask(0);
  var edges = selected.focalMax(1, 'square', 'pixels')
    .neq(selected).selfMask();
  regionLayer.setEeObject(
    selected.selfMask().visualize({palette: ['386C59'], opacity: 0.15})
      .blend(edges.visualize({palette: ['0F4D3A'], opacity: 0.9}))
      .clip(bio.geometry())
  );
  regionLayer.setShown(true);
}

var zoomRequest = 0;
function zoomToBioregion(id) {
  zoomRequest++;
  var request = zoomRequest;
  try {
    bio.eq(Number(id)).selfMask().reduceToVectors({
      scale: 3000,
      geometryType: 'bb',
      maxPixels: 1e9,
      bestEffort: true
    }).geometry().bounds(100).evaluate(function(geom, error) {
      if (request !== zoomRequest || error || !geom) {
        return;
      }
      try {
        Map.centerObject(ee.Geometry(geom));
      } catch (e) {
      }
    });
  } catch (e) {
  }
}

// LEFT PANEL
var leftPanel = ui.Panel({
  layout: ui.Panel.Layout.flow('vertical'),
  style: {
    width: '360px', padding: '18px 14px', backgroundColor: '#FFFFFF',
    stretch: 'vertical'
  }
});
leftPanel.add(label('RECOVER · Old-field condition explorer', STYLE.h1));
leftPanel.add(label(
  'Abandoned cropland in South Africa, 30 m · condition 2022 · trends 2000–2022',
  STYLE.muted
));

var aboutPanel = ui.Panel({style: {shown: false, margin: '4px 0'}});
[
  'Old fields are formerly cultivated areas where cropping has been abandoned.',
  'Degree of regeneration (DoR, 0–1) measures how much more a pixel resembles stable untransformed land of its bioregion than converted land, adjacent bioregions or invaded land.',
  'The three condition classes are near-natural, indeterminate and severely degraded; the map uses the supplied classes and bioregion thresholds.',
  'Trajectory groups combine Mann–Kendall significance (p < 0.05) with the Theil–Sen trend sign for GPP and short-vegetation height.',
  'An invaded candidate has an increase on a NIAPS-mapped invasion. A decline is a statistical decrease, not degradation; condition is shown by the classes.',
  'RECOVER data are licensed CC BY 4.0; please cite the accompanying RECOVER article and acknowledge Global Pasture Watch.'
].forEach(function(text) {
  aboutPanel.add(label(text, STYLE.muted));
});
var aboutOpen = false;
var aboutButton = ui.Button({
  label: 'About the data ▸',
  onClick: function() {
    aboutOpen = !aboutOpen;
    aboutPanel.style().set('shown', aboutOpen);
    aboutButton.setLabel(aboutOpen ? 'About the data ▾' : 'About the data ▸');
  },
  style: {
    fontSize: '11px', color: '#0F4D3A',
    margin: '8px 0 2px 0', padding: '0'
  }
});
leftPanel.add(aboutButton);
leftPanel.add(aboutPanel);
leftPanel.add(section('Map layers'));
leftPanel.add(label(
  'Use the Layers menu at the top right of the map to show several layers ' +
  'and set the opacity of each.',
  STYLE.muted
));

var legendPanel = ui.Panel({style: {stretch: 'horizontal'}});
function showLegend(name) {
  var definition = layerDefinitions[name];
  legendPanel.clear();
  legendPanel.add(definition.names ?
    categoricalLegend(definition.names, definition.colors) :
    continuousLegend(definition.vis.palette, definition.ticks, definition.units));
}
leftPanel.add(label('Legend', STYLE.muted));
leftPanel.add(ui.Select({
  items: LAYER_NAMES,
  value: LAYER_NAMES[DEFAULT_LAYER],
  onChange: showLegend,
  style: {stretch: 'horizontal', margin: '4px 0'}
}));
leftPanel.add(legendPanel);
leftPanel.add(label(
  'Zoomed out, the map shows ' + HEX_KM + ' hexagons, then ' + AGG_KM + ' cells from zoom ' +
  GRID_ZOOM + ', and 30 m pixels from zoom ' + FINE_ZOOM + '. Hexagons and cells show the ' +
  'most common class, or the mean for DoR, the index and trends; fainter ones hold less old-field land.',
  STYLE.muted
));

// REGION SUMMARY
leftPanel.add(section('Region summary'));
leftPanel.add(label('Scale', STYLE.muted));
var scaleSelect = ui.Select({
  items: ['National', 'Biome', 'Bioregion'],
  value: 'National',
  style: {stretch: 'horizontal', margin: '4px 0'}
});
var biomeFilterLabel = label('Filter bioregions by biome', STYLE.muted);
biomeFilterLabel.style().set('shown', false);
var biomeFilter = ui.Select({
  items: ['All biomes'].concat(biomeNames),
  value: 'All biomes',
  style: {stretch: 'horizontal', margin: '4px 0', shown: false}
});
var regionSelect = ui.Select({
  placeholder: 'Choose a region',
  style: {stretch: 'horizontal', margin: '4px 0', shown: false}
});
var summaryPanel = ui.Panel({style: {stretch: 'horizontal'}});
leftPanel.add(scaleSelect);
leftPanel.add(biomeFilterLabel);
leftPanel.add(biomeFilter);
leftPanel.add(regionSelect);
leftPanel.add(summaryPanel);

function renderSummary(record, title, id) {
  // The DoR filter's controls live in this panel: clear the filter when the new region cannot show them.
  var hasFilterControls = record && isReported(record, id) &&
    record.dor_hist && record.dor_hist.length === 20;
  if (!hasFilterControls && filterActive()) {
    dorRange.lo = 0;
    dorRange.hi = 1;
    applyDorFilter();
  }
  summaryPanel.clear();
  summaryPanel.add(label(title, STYLE.h2));
  if (!record) {
    summaryPanel.add(label('No summary is available for this selection.', STYLE.muted));
    return;
  }
  var reported = isReported(record, id);
  var percentages = record.cls_pct || [];
  var cards = [
    kpiCard(formatArea(record.kha), 'Old-field area')
  ];
  if (reported) {
    cards.push(kpiCard(percent(percentages[0]), 'Near-natural'));
    cards.push(kpiCard(percent(percentages[2]), 'Severely degraded'));
  }
  cards.push(kpiCard(formatArea(record.pos_kha), 'Positive trend'));
  for (var i = 0; i < cards.length; i += 2) {
    summaryPanel.add(ui.Panel({
      widgets: cards.slice(i, i + 2),
      layout: ui.Panel.Layout.flow('horizontal'),
      style: {stretch: 'horizontal', margin: '4px 0'}
    }));
  }
  if (!reported) {
    summaryPanel.add(label(
      'Not reported: too few cropland or old-field samples to score condition',
      STYLE.muted
    ));
  } else {
    if (record.cls_pct && record.kha_classed > 0) {
      summaryPanel.add(conditionChart(record));
    } else {
      summaryPanel.add(label('No condition-class shares are available.', STYLE.muted));
    }
    if (record.dor_hist && record.dor_hist.length === 20) {
      summaryPanel.add(dorFilterBlock(record));
    }
    var caption = 'Median DoR: ' + fixed(record.dor_median, 2);
    if (definedNumber(record.thr)) {
      caption += ' · Bioregion threshold: ' + fixed(record.thr, 2) +
        ' · bars below it brown, above it green';
    }
    summaryPanel.add(label(caption, STYLE.muted));
  }
  summaryPanel.add(trajectoryChart(record));
  summaryPanel.add(label(
    'Positive trend includes GPP and/or height increases, excluding invaded candidates.',
    STYLE.muted
  ));
  summaryPanel.add(label(
    'Shares are of old-field area with a condition class; trends cover all old-field pixels.',
    STYLE.muted
  ));
}

// DoR histogram plus two sliders (and chart clicks) that set the map's DoR filter.
function inRangeShare(record) {
  var hist = record.dor_hist || [];
  var total = 0;
  var kept = 0;
  for (var i = 0; i < hist.length; i++) {
    var mid = (i + 0.5) / 20;
    total += hist[i];
    if (mid >= dorRange.lo && mid <= dorRange.hi) {
      kept += hist[i];
    }
  }
  return total ? kept / total : null;
}

var applyDorFilter = ui.util.debounce(function() {
  rebuildLayers();
  setZoomNote();
}, 600);

function dorFilterBlock(record) {
  var block = ui.Panel({style: {stretch: 'horizontal', margin: '0'}});
  var chartHolder = ui.Panel({style: {stretch: 'horizontal', margin: '0'}});
  var shareLabel = label('', STYLE.muted);
  var loSlider;
  var hiSlider;
  function redraw() {
    var histogram = distributionChart(record);
    histogram.onClick(function(x) {
      if (!definedNumber(x)) {
        return;
      }
      var v = Math.round(x * 100) / 100;
      if (Math.abs(v - dorRange.lo) <= Math.abs(v - dorRange.hi)) {
        dorRange.lo = Math.min(v, dorRange.hi);
        loSlider.setValue(dorRange.lo, false);
      } else {
        dorRange.hi = Math.max(v, dorRange.lo);
        hiSlider.setValue(dorRange.hi, false);
      }
      changed();
    });
    chartHolder.clear();
    chartHolder.add(histogram);
    var share = inRangeShare(record);
    shareLabel.setValue(filterActive() && share !== null ?
      'Map filtered to DoR ' + dorRange.lo.toFixed(2) + '–' + dorRange.hi.toFixed(2) +
        ' · about ' + (100 * share).toFixed(0) + '% of the scored pixels here' :
      'Drag the sliders, or click the chart, to show only pixels in a DoR range on the map.');
  }
  function changed() {
    redraw();
    applyDorFilter();
  }
  loSlider = ui.Slider({
    min: 0, max: 1, step: 0.01, value: dorRange.lo,
    onChange: function(v) {
      dorRange.lo = Math.min(v, dorRange.hi);
      loSlider.setValue(dorRange.lo, false);
      changed();
    },
    style: {stretch: 'horizontal', margin: '0'}
  });
  hiSlider = ui.Slider({
    min: 0, max: 1, step: 0.01, value: dorRange.hi,
    onChange: function(v) {
      dorRange.hi = Math.max(v, dorRange.lo);
      hiSlider.setValue(dorRange.hi, false);
      changed();
    },
    style: {stretch: 'horizontal', margin: '0'}
  });
  function sliderRow(text, slider) {
    return ui.Panel({
      widgets: [
        label(text, {fontSize: '11px', color: '#5F6B6D', width: '34px', margin: '6px 4px 0 0'}),
        slider
      ],
      layout: ui.Panel.Layout.flow('horizontal'),
      style: {stretch: 'horizontal', margin: '0'}
    });
  }
  block.add(chartHolder);
  block.add(sliderRow('Min', loSlider));
  block.add(sliderRow('Max', hiSlider));
  block.add(ui.Panel({
    widgets: [
      shareLabel,
      ui.Button({
        label: 'Reset',
        onClick: function() {
          dorRange.lo = 0;
          dorRange.hi = 1;
          loSlider.setValue(0, false);
          hiSlider.setValue(1, false);
          changed();
        },
        style: {fontSize: '11px', margin: '2px 0', padding: '0'}
      })
    ],
    layout: ui.Panel.Layout.flow('horizontal'),
    style: {stretch: 'horizontal', margin: '0'}
  }));
  block.add(label(
    'The filter hides pixels without a DoR score (unreported bioregions). Zoomed out, it uses ' +
    'the mean DoR of each hexagon or cell.',
    STYLE.muted
  ));
  redraw();
  return block;
}

function updateRegion() {
  zoomRequest++;
  var scale = scaleSelect.getValue();
  var selection = regionSelect.getValue();
  if (scale === 'National') {
    highlightRegion(null);
    renderSummary(STATS.national, 'South Africa', null);
  } else if (scale === 'Biome' && selection) {
    highlightRegion(idsForBiome(selection));
    renderSummary(STATS.biome[selection], selection, null);
  } else if (scale === 'Bioregion' && selection) {
    highlightRegion([selection]);
    var record = STATS.bioregion[selection];
    renderSummary(record, record.name, selection);
    zoomToBioregion(selection);
  } else {
    highlightRegion(null);
    summaryPanel.clear();
    summaryPanel.add(label('No regions match this selection.', STYLE.muted));
  }
}

function refreshRegionChoices() {
  var scale = scaleSelect.getValue();
  var isBioregion = scale === 'Bioregion';
  biomeFilterLabel.style().set('shown', isBioregion);
  biomeFilter.style().set('shown', isBioregion);
  regionSelect.style().set('shown', scale !== 'National');
  if (scale === 'National') {
    updateRegion();
    return;
  }
  var previous = regionSelect.getValue();
  var items;
  if (scale === 'Biome') {
    items = biomeNames.map(function(name) {
      return {label: name, value: name};
    });
  } else {
    var filter = biomeFilter.getValue();
    var ids = filter === 'All biomes' ?
      bioregionIds : idsForBiome(filter);
    items = ids.map(function(id) {
      return {label: STATS.bioregion[id].name || id, value: id};
    });
  }
  regionSelect.setValue(null, false);
  regionSelect.items().reset(items);
  var next = null;
  items.forEach(function(item) {
    if (item.value === previous) {
      next = previous;
    }
  });
  if (next === null && items.length) {
    next = items[0].value;
  }
  regionSelect.setValue(next, false);
  regionSelect.setDisabled(!items.length);
  updateRegion();
}

scaleSelect.onChange(refreshRegionChoices);
biomeFilter.onChange(refreshRegionChoices);
regionSelect.onChange(updateRegion);

leftPanel.add(label('Click any pixel for its details.', {
  fontSize: '12px', fontWeight: 'bold', color: '#1F2A2E',
  margin: '20px 0 6px 0'
}));
leftPanel.add(label(
  'Data: RECOVER (CC BY 4.0) · GPP & height: Global Pasture Watch',
  STYLE.muted
));

// Arrow tab on the map's left edge, next to the panel; hides and shows the panel.
var leftPanelShown = true;
var panelToggle = ui.Button({
  label: '◀',
  onClick: function() {
    leftPanelShown = !leftPanelShown;
    leftPanel.style().set('shown', leftPanelShown);
    panelToggle.setLabel(leftPanelShown ? '◀' : '▶');
  },
  style: {
    position: 'middle-left', margin: '0', padding: '0',
    fontSize: '12px', color: '#5F6B6D'
  }
});

// PIXEL INSPECTOR
var clickRequest = 0;
var pixelPanel = ui.Panel({
  layout: ui.Panel.Layout.flow('vertical'),
  style: {
    position: 'bottom-right', width: '360px', maxHeight: '80%', shown: false,
    padding: '12px 14px', backgroundColor: 'rgba(255,255,255,0.97)'
  }
});
var pixelBody = ui.Panel({style: {stretch: 'horizontal'}});
pixelPanel.add(ui.Panel({
  widgets: [
    label('Selected pixel', {
      fontSize: '14px', fontWeight: 'bold', color: '#1F2A2E',
      stretch: 'horizontal', margin: '8px 0'
    }),
    ui.Button({
      label: '×',
      onClick: function() {
        clickRequest++;
        pixelPanel.style().set('shown', false);
        markerLayer.setShown(false);
      },
      style: {margin: '0', padding: '0', fontSize: '20px'}
    })
  ],
  layout: ui.Panel.Layout.flow('horizontal'),
  style: {stretch: 'horizontal'}
}));
pixelPanel.add(pixelBody);

function trendDescription(name, slope, p, digits, units) {
  var text = name + ': ' + signed(slope, digits) + ' ' + units +
    ' · ' + pLabel(p);
  if (definedNumber(p)) {
    text += ' · ' +
      (p < 0.05 ? 'significant (p < 0.05)' : 'no significant trend');
  }
  return text;
}

function earthUrl(lat, lon) {
  return 'https://earth.google.com/web/search/' +
    lat.toFixed(6) + ',' + lon.toFixed(6) + '/@' +
    lat.toFixed(8) + ',' + lon.toFixed(8) + ',750a,1000d,35y,0h,0t,0r';
}

function renderPixel(result, coordinates) {
  pixelBody.clear();
  pixelBody.add(label(
    coordinates.lon.toFixed(5) + ', ' + coordinates.lat.toFixed(5) +
      ' · longitude, latitude',
    STYLE.muted
  ));
  pixelBody.add(ui.Label({
    value: 'Open this point in Google Earth ↗',
    targetUrl: earthUrl(coordinates.lat, coordinates.lon),
    style: {fontSize: '12px', color: '#0F4D3A', margin: '0 0 6px 0'}
  }));
  var regionId = definedNumber(result.bioregion) ?
    Math.round(result.bioregion) : null;
  var region = regionId !== null && regionId !== 0 ?
    STATS.bioregion[String(regionId)] : null;
  if (region) {
    pixelBody.add(label(region.name + ' · ' + region.biome, STYLE.h2));
  } else {
    pixelBody.add(label(
      regionId === 0 ? 'Outside the bioregion map' : 'Bioregion unavailable',
      STYLE.muted
    ));
  }

  var conditionCode = result.condition_class;
  var groupCode = result.trajectory_group;
  var trajectoryCode = result.traj_class;
  var isOldField = (
    definedNumber(conditionCode) && conditionCode >= 1 && conditionCode <= 3
  ) || (
    definedNumber(groupCode) && groupCode >= 1 && groupCode <= 6
  ) || (
    definedNumber(trajectoryCode) && trajectoryCode >= 1 && trajectoryCode <= 7
  );

  if (!isOldField) {
    pixelBody.add(label('Not an old-field pixel in this dataset', STYLE.h2));
  } else {
    pixelBody.add(section('Condition · 2022'));
    if (conditionCode >= 1 && conditionCode <= 3) {
      pixelBody.add(pill(
        CONDITION_NAMES[conditionCode - 1],
        CONDITION_COLORS[conditionCode - 1]
      ));
    } else {
      pixelBody.add(label('Condition class unavailable', STYLE.muted));
    }
    if (definedNumber(result.dor)) {
      pixelBody.add(label(
        'DoR ' + fixed(result.dor, 2) +
        ' (' + fixed(result.dor_lo, 2) + '–' + fixed(result.dor_hi, 2) +
        ', 95% interval) · threshold ' + fixed(result.dor_threshold, 2),
        STYLE.label
      ));
    } else {
      pixelBody.add(label(
        'No condition score for this pixel (bioregion not reported or no class).',
        STYLE.muted
      ));
    }
    if (region && !isReported(region, String(Math.round(result.bioregion)))) {
      pixelBody.add(label(
        'Regional condition summary is not reported because of limited samples.',
        STYLE.muted
      ));
    }

    pixelBody.add(section('Trajectory · 2000–2022'));
    if (groupCode >= 1 && groupCode <= 6) {
      pixelBody.add(pill(GROUP_NAMES[groupCode - 1], GROUP_COLORS[groupCode - 1]));
    }
    if (trajectoryCode >= 1 && trajectoryCode <= 7) {
      pixelBody.add(label(TRAJECTORY_NAMES[trajectoryCode - 1], STYLE.muted));
    }
    pixelBody.add(label(trendDescription(
      'GPP trend', result.gpp_slope, result.gpp_p, 2,
      'g C m⁻² yr⁻¹ per year'
    ), STYLE.label));
    pixelBody.add(label(trendDescription(
      'Height trend', result.svh_slope, result.svh_p, 3, 'm per year'
    ), STYLE.label));
  }

  pixelBody.add(section('Annual observations'));
  pixelBody.add(timeSeriesPanel(
    result, 'G', 'GPP (g C m⁻² yr⁻¹)',
    '#2E7D32', '#174C1D', result.gpp_p
  ));
  pixelBody.add(timeSeriesPanel(
    result, 'S', 'Short-vegetation height (m)',
    '#1565C0', '#0B365F', result.svh_p
  ));
  pixelBody.add(label(
    'Dashed lines are Theil–Sen fits calculated from the available annual observations. ' +
    'Significance and the pixel trend values above come from the RECOVER trend asset.',
    STYLE.muted
  ));
}

Map.onClick(function(coordinates) {
  clickRequest++;
  var request = clickRequest;
  var point = ee.Geometry.Point([coordinates.lon, coordinates.lat]);
  var marker = ee.FeatureCollection([ee.Feature(point)]).style({
    color: '202C31',
    fillColor: 'FFFFFF66',
    pointSize: 8,
    pointShape: 'circle',
    width: 2
  });
  markerLayer.setVisParams({});
  markerLayer.setEeObject(marker);
  markerLayer.setShown(true);
  pixelPanel.style().set('shown', true);
  pixelBody.clear();
  pixelBody.add(label(
    coordinates.lon.toFixed(5) + ', ' + coordinates.lat.toFixed(5),
    STYLE.muted
  ));
  pixelBody.add(label('Loading…', STYLE.h2));

  pixelStack.reduceRegion({
    reducer: ee.Reducer.first(),
    geometry: point,
    crs: classes.select(0).projection(),
    maxPixels: 10000
  }).evaluate(function(result, error) {
    if (request !== clickRequest) {
      return;
    }
    if (error || !result) {
      pixelBody.clear();
      pixelBody.add(label(
        'Could not load this pixel. Please click again.',
        STYLE.label
      ));
      return;
    }
    renderPixel(result, coordinates);
  });
});

// INIT
ui.root.setLayout(ui.Panel.Layout.flow('horizontal'));
Map.style().set('stretch', 'both');
ui.root.add(leftPanel);
ui.root.add(Map);
Map.add(panelToggle);
Map.add(zoomNote);
Map.add(pixelPanel);
showLegend(LAYER_NAMES[DEFAULT_LAYER]);
refreshRegionChoices();
