// Load the RECOVER 2022 layers after upload; set ROOT to your asset folder.
var ROOT = 'projects/<your-project>/assets/recover/';

var condition_2022 = ee.Image(ROOT + 'condition_2022').rename(['dor', 'dor_lo', 'dor_hi', 'dor_threshold', 'condition_index'])
    .multiply(ee.Image.constant([0.0001, 0.0001, 0.0001, 0.0001, 0.0001])).rename(['dor', 'dor_lo', 'dor_hi', 'dor_threshold', 'condition_index']);
var classes_2022 = ee.Image(ROOT + 'classes_2022').rename(['condition_class', 'trajectory_group', 'traj_class']);
var trends_2000_2022 = ee.Image(ROOT + 'trends_2000_2022').rename(['gpp_slope', 'svh_slope', 'gpp_p', 'svh_p'])
    .multiply(ee.Image.constant([0.01, 0.001, 0.0001, 0.0001])).rename(['gpp_slope', 'svh_slope', 'gpp_p', 'svh_p']);

var classVis = {bands: ['condition_class'], min: 1, max: 3, palette: ['0F4D3A', 'BDBDBD', 'C2802B']};
Map.addLayer(classes_2022, classVis, 'Condition class 2022');
// DoR rescaled to 0-1 for display (Supplementary Note S3); compare classes, not DoR values, between bioregions.
Map.addLayer(condition_2022.select('condition_index'), {min: 0.1, max: 0.9, palette: ['C2802B', 'F5F5F5', '0F4D3A']}, 'DoR 2022 (rescaled)', false);
Map.setCenter(24.5, -31.5, 6);
