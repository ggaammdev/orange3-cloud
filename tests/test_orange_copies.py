"""Code that follows Orange's own code, because Orange's widgets can't be
subclassed or need Qt (the machine has none), names here the Orange functions
and classes it follows, with a fingerprint of each one's source.

When a newer Orange changes one of them, this test fails (in the daily check
against the newest Orange) and names the copy to update. Update the copy, then
record the new fingerprints: ``python tests/test_orange_copies.py`` prints
them. The copies follow Orange 3.41, so older Orange (CI's) isn't compared.
"""

import hashlib
import importlib
import inspect
import math
import re

import pytest
from Orange.version import short_version

#: The Orange version the copies follow; older versions aren't compared.
FOLLOWS = (3, 41)

_DISCRETIZE = "Orange.widgets.data.owdiscretize"
_EDIT_DOMAIN = "Orange.widgets.data.oweditdomain"
_CREATE_CLASS = "Orange.widgets.data.owcreateclass"
_FEATURE_CONSTRUCTOR = "Orange.widgets.data.owfeatureconstructor"
_RANK = "Orange.widgets.data.owrank"
_TABLE = "Orange.widgets.data.owtable"
_CONCATENATE = "Orange.widgets.data.owconcatenate:OWConcatenate"
_MERGE = "Orange.widgets.data.owmergedata:OWMergeData"
_DATA_INDEX = "Orange.widgets.data.owselectbydataindex:OWSelectByDataIndex"
_SAMPLER = "Orange.widgets.data.owdatasampler"
_RANDOMIZE = "Orange.widgets.data.owrandomize:OWRandomize"
_UNIQUE = "Orange.widgets.data.owunique:OWUnique"
_GROUP_BY = "Orange.widgets.data.owgroupby"
_PIVOT = "Orange.widgets.data.owpivot"
_AGGREGATE = "Orange.widgets.data.owaggregatecolumns"
_SPLIT = "Orange.widgets.data.owsplit"
_PARAMETER_FITTER = "Orange.widgets.evaluate.owparameterfitter"
_PERMUTATION_PLOT = "Orange.widgets.evaluate.owpermutationplot"
_TEST_AND_SCORE = "Orange.widgets.evaluate.owtestandscore:OWTestAndScore"
_COLUMN_PREDICTOR = "Orange.widgets.evaluate.owfeatureaspredictor:OWFeatureAsPredictor"
_IMPUTE = "Orange.widgets.data.owimpute"
_IMPUTERS = "Orange.preprocess.impute"
_MELT = "Orange.widgets.data.owmelt"
_TRANSPOSE = "Orange.widgets.data.owtranspose"
_CREATE_INSTANCE = "Orange.widgets.data.owcreateinstance"
_WRITER = "Orange.data.io_base:_FileWriter"
_ANNOTATED = "Orange.widgets.utils.annotated_data"
_DBSCAN = "Orange.widgets.unsupervised.owdbscan"
_LOUVAIN = "Orange.widgets.unsupervised.owlouvainclustering"
_MANIFOLD = "Orange.widgets.unsupervised.owmanifoldlearning"
_EMBEDDINGS = "Orange.projection.manifold"
_SOM = "Orange.widgets.unsupervised.owsom"
_COMMUNITIES = "community.community_louvain"
_DISTRIBUTIONS = "Orange.widgets.visualize.owdistributions"
_BOX_PLOT = "Orange.widgets.visualize.owboxplot"
_VIOLIN_PLOT = "Orange.widgets.visualize.owviolinplot"
_BAR_PLOT = "Orange.widgets.visualize.owbarplot"
_LINE_PLOT = "Orange.widgets.visualize.owlineplot"
_SIEVE = "Orange.widgets.visualize.owsieve"
_MOSAIC = "Orange.widgets.visualize.owmosaic"
_VIZRANK = "Orange.widgets.visualize.utils.vizrank"
_HEAT_MAP = "Orange.widgets.visualize.owheatmap"
_HEAT_MAP_GRID = "Orange.widgets.visualize.utils.heatmap"
_SCATTER_GRAPH = "Orange.widgets.visualize.owscatterplotgraph"
_PROJECTION = "Orange.widgets.visualize.utils.widget"
_LINEAR_PROJECTION = "Orange.widgets.visualize.owlinearprojection"
_RADVIZ = "Orange.widgets.visualize.owradviz"
_FREEVIZ = "Orange.widgets.visualize.owfreeviz"
_FREEVIZ_FORCES = "Orange.projection.freeviz:FreeViz"
_SILHOUETTE = "Orange.widgets.visualize.owsilhouetteplot"
_VENN = "Orange.widgets.visualize.owvenndiagram"
_DISTANCE = "Orange.distance.distance"
_DISTANCE_MATRIX = "Orange.widgets.unsupervised.owdistancematrix"
_DISTANCE_MODEL = "Orange.widgets.utils.distmatrixmodel"
_DISTANCE_MAP = "Orange.widgets.unsupervised.owdistancemap"
_DISTANCE_FILE = "Orange.misc.distmatrix:DistMatrix"
_DISTANCE_SHEET = "Orange.misc._distmatrix_xlsx"
_DISTANCE_TRANSFORMATION = "Orange.widgets.unsupervised.owdistancetransformation"
_PCA = "Orange.widgets.unsupervised.owpca"
_CORRELATIONS = "Orange.widgets.data.owcorrelations"
_CORRESPONDENCE = "Orange.widgets.unsupervised.owcorrespondence"
_OUTLIERS = "Orange.widgets.data.owoutliers"
_DETECTION = "Orange.classification.outlier_detection"
_NEIGHBORS = "Orange.widgets.data.owneighbors:OWNeighbors"
_RULES = "Orange.widgets.model.owrules"
_FOREST = "Orange.widgets.visualize.owpythagoreanforest:OWPythagoreanForest"
_NOMOGRAM = "Orange.widgets.visualize.ownomogram:OWNomogram"

#: Each copy in the add-on, and the fingerprint of each Orange function or
#: class (``module:qualified name``) it follows.
COPIES: dict[str, dict[str, str]] = {
    "protocol/recipes/discretize.py: DiscretizeColumns and its functions": {
        f"{_DISCRETIZE}:Methods": "fb13a5ff84594bd5",
        f"{_DISCRETIZE}:variable_key": "56528c22056bbc22",
        f"{_DISCRETIZE}:_fixed_width_discretization": "240fba263651e010",
        f"{_DISCRETIZE}:_fixed_time_width_discretization": "4920eee78815b6b5",
        f"{_DISCRETIZE}:_mdl_discretization": "01467d4400782a6f",
        f"{_DISCRETIZE}:_custom_discretization": "503733646253ae5b",
        f"{_DISCRETIZE}:OWDiscretize._discretize_var": "15b14a8eb15b44a7",
    },
    "protocol/recipes/categories.py: ColumnCategories and its functions": {
        f"{_EDIT_DOMAIN}:GroupItemsDialog": "48eb7fa888c8a262",
        f"{_EDIT_DOMAIN}:categorical_from_vector": "844ade8774d8465b",
        f"{_EDIT_DOMAIN}:apply_reinterpret_c": "e0e5d70e461d4eba",
        f"{_EDIT_DOMAIN}:apply_reinterpret_s": "9e29d2f38246da1e",
        f"{_EDIT_DOMAIN}:apply_transform_discete": "83f5888bbec468ae",
    },
    "protocol/recipes/create_class.py: CreateClass and its functions": {
        f"{_CREATE_CLASS}:unique_in_order_mapping": "88b43fe63ec0e475",
        f"{_CREATE_CLASS}:OWCreateClass.class_labels": "72a6c5266ec78364",
        f"{_CREATE_CLASS}:OWCreateClass.update_counts": "51ccd0e8855a34f5",
        f"{_CREATE_CLASS}:OWCreateClass._create_variable": "182e2843897a5498",
    },
    "protocol/recipes/concatenate.py: Concatenate and its functions": {
        f"{_CONCATENATE}.commit": "38bffde2d652a9a9",
        f"{_CONCATENATE}._dumb_tables": "3bef1f50ea0ad5fc",
        f"{_CONCATENATE}.merge_domains": "39c9972c89419521",
        f"{_CONCATENATE}._get_part": "7bc47bf77068ae44",
        f"{_CONCATENATE}._unique_vars": "a7039d5be3f13002",
    },
    "protocol/recipes/merge.py: MergeData and its functions": {
        f"{_MERGE}.merge": "d32fcf56da241812",
        f"{_MERGE}._check_uniqueness": "08fc8f892cbfbde9",
        f"{_MERGE}._compute_reduced_extra_data": "a243954f799c78ec",
        f"{_MERGE}._values": "b3962cdb9351d9a1",
        f"{_MERGE}._left_join_indices": "828157eef1c83ace",
        f"{_MERGE}._inner_join_indices": "ac5310e1b35d8b89",
        f"{_MERGE}._outer_join_indices": "c4cb49c637f08c08",
        f"{_MERGE}._join_table_by_indices": "25ce9e7c426e8636",
        f"{_MERGE}._domain_rename_duplicates": "613667a31de4633a",
        f"{_MERGE}._join_array_by_indices": "321dff1c7b578676",
    },
    "server/ops/stats/shared_values.py: shared_value_stats": {
        f"{_MERGE}._find_best_match": "35d37983d485e99d",
    },
    "protocol/recipes/data_index.py: ByDataIndex": {
        f"{_DATA_INDEX}.commit": "a5c85d68861a80c5",
    },
    "protocol/recipes/sampling.py: Sampling and Sample": {
        f"{_SAMPLER}:SampleFoldIndices": "c2d3d934aedcb615",
        f"{_SAMPLER}:SampleRandomN": "6a9ae261b0996fb7",
        f"{_SAMPLER}:SampleRandomP": "0a63dcec9335a018",
        f"{_SAMPLER}:SampleBootstrap": "6818292796689bac",
        f"{_SAMPLER}:OWDataSampler.sample": "0af0b530d1a58fba",
    },
    "protocol/recipes/sampling.py: ShuffledValues": {
        f"{_RANDOMIZE}.commit": "47e2af52b68b312d",
        "Orange.preprocess.preprocess:Randomize": "cd86e5754ac2e6ca",
    },
    "protocol/recipes/unique.py: row_groups and chosen_rows": {
        f"{_UNIQUE}._compute_unique_data": "b758b92b669ef6ce",
    },
    "protocol/recipes/group_by.py: GroupBy and its functions": {
        f"{_GROUP_BY}:AGGREGATIONS": "5aa77fb036ec5d6b",
        f"{_GROUP_BY}:concatenate": "fcac4662d119f968",
        f"{_GROUP_BY}:std": "3a55856f2e3aa0f7",
        f"{_GROUP_BY}:var": "cab8e955172183fb",
        f"{_GROUP_BY}:span": "13a104cbd9fe709a",
        f"{_GROUP_BY}:_run": "cfcf2f7529d1fb99",
        "Orange.data.aggregate:OrangeTableGroupBy": "967c8d9228976ac1",
        "Orange.data.pandas_compat:vars_from_df": "f0917ecf4e1c6931",
        "Orange.data.pandas_compat:_convert_datetime": "ddb3434bc4cc8b0c",
        "Orange.data.pandas_compat:table_to_frame": "d80023384aff9b62",
    },
    "protocol/recipes/pivot.py: PivotTable, GroupedData and their functions": {
        f"{_PIVOT}:Pivot": "8db578ef90a175f9",
    },
    "protocol/recipes/aggregate.py: AggregatedColumn and its functions": {
        f"{_AGGREGATE}:nancount_nonzero": "dddabde2b930825f",
        f"{_AGGREGATE}:OWAggregateColumns._compute_data": "06b88f2e3a44fdcb",
        f"{_AGGREGATE}:OWAggregateColumns._compute_column": "5b70e1c0880fdcad",
        f"{_AGGREGATE}:OWAggregateColumns._new_var": "fb58358aaaa74039",
        f"{_AGGREGATE}:OWAggregateColumns._new_var_name": "54222e0f846588e8",
    },
    "protocol/recipes/split.py: SplitColumn and the stand-ins for Split's classes": {
        f"{_SPLIT}:get_substrings": "0c290e6d837a6e6f",
        f"{_SPLIT}:SplitColumnBase": "aba7c39ed0d581b2",
        f"{_SPLIT}:SplitColumnOneHot": "c4d2556203922711",
        f"{_SPLIT}:SplitColumnCounts": "d65f2ca5b63ebe28",
        f"{_SPLIT}:StringEncodingBase": "f61dba9fa2bc9fd8",
        f"{_SPLIT}:OneHotStrings": "f339ddf7231f1106",
        f"{_SPLIT}:CountStrings": "393d4906c9181e86",
        f"{_SPLIT}:DiscreteEncoding": "b345e91bdfbefbbd",
        f"{_SPLIT}:OWSplit.apply": "27b121e65339a9e8",
        f"{_SPLIT}:OWSplit._get_compute_value": "03f02f277173d03d",
        f"{_SPLIT}:OWSplit._get_new_columns": "6e6fa4525b9bb955",
    },
    "protocol/recipes/impute.py: ImputeColumns, RandomValues and their functions": {
        f"{_IMPUTE}:Method": "7aa692ac05aa4224",
        f"{_IMPUTE}:var_key": "c22327bdde18d4f5",
        f"{_IMPUTE}:OWImpute.commit": "0b09bad03e5a0214",
        f"{_IMPUTERS}:Model": "6737c22234187104",
        f"{_IMPUTERS}:ReplaceUnknownsModel": "c1bf044701775d6f",
        f"{_IMPUTERS}:FixedValueByType": "e26c206e96d66005",
        f"{_IMPUTERS}:Random": "1e35420c8e7218b3",
        f"{_IMPUTERS}:ReplaceUnknownsRandom": "42f82f89d0e97662",
    },
    "protocol/recipes/reshape.py: Melt": {
        f"{_MELT}:OWMelt._reshape_to_long": "2ab92439df438c0f",
        f"{_MELT}:OWMelt._get_useful_vars": "e60154f5a0b0f909",
        f"{_MELT}:OWMelt._prepare_domain": "87a1df2fd4e4cc06",
        f"{_MELT}:OWMelt._notnan_mask": "b650d5ee7d1020ff",
    },
    "server/ops/derive.py: _apply": {
        "Orange.preprocess.preprocess:PreprocessorList": "3cae9ace80c844ff",
    },
    "server/ops/stats/unique.py: unique_stats": {
        f"{_MELT}:OWMelt._is_unique": "4bfa378f7f1c099c",
    },
    "protocol/recipes/reshape.py: Transpose and different_names": {
        f"{_TRANSPOSE}:run": "0fe2ab953f97ebc8",
        "Orange.data.table:Table.transpose": "cd4a91d36b322cc2",
        "Orange.data.util:get_unique_names_duplicates": "3a0a3405607247aa",
        "Orange.data.util:get_indices": "bde0828742c549ac",
    },
    "protocol/pickles.py: _restore_domain": {
        "Orange.data.domain:Domain.__eq__": "c21db76961025e5b",
        "Orange.data.domain:Domain.__setstate__": "05921727eb52f01e",
    },
    "widgets/owcloudconcatenate.py: OWCloudConcatenate": {
        _CONCATENATE: "6a73e6b30c999c0c",
    },
    "widgets/owcloudmergedata.py: OWCloudMergeData": {
        _MERGE: "8504572bcddacf12",
    },
    "widgets/owcloudselectbydataindex.py: OWCloudSelectByDataIndex": {
        _DATA_INDEX: "d692cbba394e8500",
    },
    "widgets/owclouddatasampler.py: OWCloudDataSampler": {
        f"{_SAMPLER}:OWDataSampler": "4c0119bc681caba4",
    },
    "widgets/owcloudrandomize.py: OWCloudRandomize": {
        _RANDOMIZE: "c60828047c4b848f",
    },
    "widgets/owcloudfeatureaspredictor.py: OWCloudFeatureAsPredictor": {
        _COLUMN_PREDICTOR: "338dd1a260e0ce88",
        "Orange.modelling.column:valid_prob_range": "84cfe092748ccb47",
    },
    "widgets/owcloudparameterfitter.py: OWCloudParameterFitter": {
        f"{_PARAMETER_FITTER}:OWParameterFitter": "be63b58283cd63de",
        f"{_PARAMETER_FITTER}:FitterPlot": "dd21bbad5dd488ba",
        f"{_PARAMETER_FITTER}:_search": "4768bd6b4d928fc1",
        "Orange.base:Learner.FittedParameter": "ca2ccfaad5e73f02",
    },
    "widgets/owcloudpermutationplot.py: OWCloudPermutationPlot": {
        f"{_PERMUTATION_PLOT}:OWPermutationPlot": "736718ceca2ee0cd",
        f"{_PERMUTATION_PLOT}:PermutationPlot": "e8fd13d3d4f8d213",
        f"{_PERMUTATION_PLOT}:permutation": "3d91491f17ebe8f9",
    },
    "widgets/owcloudunique.py: OWCloudUnique": {
        _UNIQUE: "b7c406c1d575f36d",
    },
    "widgets/owcloudgroupby.py: OWCloudGroupBy": {
        f"{_GROUP_BY}:OWGroupBy": "1e7952c87df968f4",
        f"{_GROUP_BY}:VarTableModel": "c4c695e982ae83b7",
        f"{_GROUP_BY}:CheckBox": "f6acd6b29db9dbf8",
    },
    "widgets/owcloudpivottable.py: OWCloudPivotTable and its view": {
        f"{_PIVOT}:OWPivot": "5b06bd6a6eecde84",
        f"{_PIVOT}:PivotTableView": "a1ba3b19f7f1bc8e",
    },
    "widgets/owcloudaggregatecolumns.py: OWCloudAggregateColumns": {
        f"{_AGGREGATE}:OWAggregateColumns": "89070228477d985e",
    },
    "widgets/owcloudsplit.py: OWCloudSplit": {
        f"{_SPLIT}:OWSplit": "048e71ebf5c3bd58",
    },
    "widgets/owcloudmelt.py: OWCloudMelt": {
        f"{_MELT}:OWMelt": "716b6622ec24c69f",
        f"{_MELT}:MeltContextHandler": "23120ec377cc2450",
    },
    "widgets/owcloudtranspose.py: OWCloudTranspose": {
        f"{_TRANSPOSE}:OWTranspose": "ce5995e192a70693",
    },
    "widgets/owcloudimpute.py: OWCloudImpute": {
        f"{_IMPUTE}:OWImpute": "29986d043fa10140",
    },
    "protocol/recipes/instance.py: CreatedInstance and WithInstance": {
        f"{_CREATE_INSTANCE}:OWCreateInstance._create_data_from_values": "496e00372c88b02d",
        f"{_CREATE_INSTANCE}:OWCreateInstance._append_to_data": "e8cc549bda820cdb",
    },
    "widgets/owcloudcreateinstance.py: OWCloudCreateInstance and its model": {
        f"{_CREATE_INSTANCE}:VariableItemModel": "d987a78c448c7acb",
        f"{_CREATE_INSTANCE}:VariableDelegate": "3ff896b7dd9ef56a",
        f"{_CREATE_INSTANCE}:ContinuousVariableEditor": "71b1d0dad21f95ea",
        f"{_CREATE_INSTANCE}:OWCreateInstance": "cdcd2f72153dfb83",
    },
    "widgets/owclouddatainfo.py: OWCloudDataInfo and its functions": {
        "Orange.widgets.data.owdatainfo:OWDataInfo": "364dc2e266419864",
    },
    "widgets/owcloudsavedata.py: OWCloudSaveData, server/table_writer.py: write_table": {
        "Orange.widgets.data.owsave:OWSave": "97049795f2caee1b",
        "Orange.widgets.utils.save.owsavebase:OWSaveBase": "a9c552b402b1be6b",
        f"{_WRITER}.write_data": "4b863e6e1f7f0c58",
        f"{_WRITER}.formatter": "116bc3e447bb88d7",
    },
    "server/orange_header.py: header_rows": {
        f"{_WRITER}.header_names": "4fc1eca276640f36",
        f"{_WRITER}.header_types": "3aa6a354374b3020",
        f"{_WRITER}.header_flags": "adab6cae1011066f",
        "Orange.data.io_base:Flags": "1fec669d1400ab31",
    },
    "widgets/owclouddiscretize.py: OWCloudDiscretize": {
        f"{_DISCRETIZE}:OWDiscretize": "593f564d5874458a",
    },
    "widgets/owcloudcategories.py: OWCloudCategories": {
        f"{_EDIT_DOMAIN}:GroupItemsDialog": "48eb7fa888c8a262",
    },
    "widgets/owcloudcreateclass.py: OWCloudCreateClass": {
        f"{_CREATE_CLASS}:OWCreateClass": "616918f77c6840ae",
    },
    "widgets/owcloudrank.py: OWCloudRank": {
        f"{_RANK}:OWRank": "b65bd2a45c5dcd6e",
    },
    "widgets/owcloudpurgedomain.py: OWCloudPurgeDomain": {
        "Orange.widgets.data.owpurgedomain:OWPurgeDomain": "904d546404e30355",
    },
    "protocol/recipes/selection.py: SelectedRows and AnnotatedRows": {
        f"{_ANNOTATED}:domain_with_annotation_column": "af49d388160808ca",
        f"{_ANNOTATED}:_table_with_annotation_column": "1bc8c1a1e14d64a2",
        f"{_ANNOTATED}:create_annotated_table": "f944d5c4176b0a96",
        f"{_ANNOTATED}:create_groups_table": "c85974b2dcfdee71",
    },
    "widgets/selection.py: BarSelection": {
        f"{_DISTRIBUTIONS}:OWDistributions._on_item_clicked": "51625a22d942cb58",
        f"{_DISTRIBUTIONS}:OWDistributions.reset_select": "81dd964815e6a583",
        f"{_DISTRIBUTIONS}:OWDistributions.keyPressEvent": "df73428233961c53",
        f"{_DISTRIBUTIONS}:OWDistributions.keyReleaseEvent": "af247861dc3dcbb2",
    },
    "widgets/selection.py: group_change and compressed": {
        f"{_SCATTER_GRAPH}:OWScatterPlotBase.select_by_indices": "792eab1053dca984",
        f"{_SCATTER_GRAPH}:OWScatterPlotBase.selection_select": "6fe42398863bf0b9",
        f"{_SCATTER_GRAPH}:OWScatterPlotBase.selection_append": "df7c1c13af5b8463",
        f"{_SCATTER_GRAPH}:OWScatterPlotBase.selection_new_group": "2921db4e02e2d1b0",
        f"{_SCATTER_GRAPH}:OWScatterPlotBase.selection_remove": "3fc92b6c3ce801ca",
        f"{_SCATTER_GRAPH}:OWScatterPlotBase._compress_indices": "b996ee163472e143",
    },
    "widgets/owclouddistributions.py: OWCloudDistributions": {
        f"{_DISTRIBUTIONS}:OWDistributions.grouped_selection": "aea103b0e72ebc84",
        f"{_DISTRIBUTIONS}:OWDistributions.str_int": "0ee41843560e9b33",
        f"{_DISTRIBUTIONS}:OWDistributions._reduce_selection": "5d9393457cc8a54d",
        f"{_DISTRIBUTIONS}:OWDistributions.apply": "a2e78e38766354ce",
        f"{_DISTRIBUTIONS}:OWDistributions._get_output_indices_disc": "1ede1138dddb43e7",
        f"{_DISTRIBUTIONS}:OWDistributions._get_output_indices_cont": "52cb7cd37c8982cb",
        f"{_DISTRIBUTIONS}:OWDistributions._get_histogram_indices": "f6959079d4e9a5c4",
        f"{_DISTRIBUTIONS}:OWDistributions._get_cont_baritem_indices": "73dfcf910c80adf2",
    },
    "widgets/owcloudboxplot.py: OWCloudBoxPlot's selection": {
        f"{_BOX_PLOT}:FilterGraphicsRectItem": "a5fef77ca0c71f5d",
        f"{_BOX_PLOT}:OWBoxPlot.on_selection_changed": "b651076926db61ee",
        f"{_BOX_PLOT}:OWBoxPlot.commit": "2223c8cc40474af7",
        f"{_BOX_PLOT}:OWBoxPlot._gather_conditions": "61e488e2b5ce72d8",
    },
    "widgets/owcloudviolinplot.py: OWCloudViolinPlot": {
        f"{_VIOLIN_PLOT}:scale_density": "f02fd38f2178cae1",
        f"{_VIOLIN_PLOT}:ViolinItem": "4663445465c39453",
        f"{_VIOLIN_PLOT}:StripItem": "48e5330aa79c84d2",
        f"{_VIOLIN_PLOT}:ViolinPlot": "900a90a372304c71",
        f"{_VIOLIN_PLOT}:OWViolinPlot": "e27c8ddf9bef33a0",
    },
    "widgets/owcloudbarplot.py: OWCloudBarPlot": {
        f"{_BAR_PLOT}:BarPlotGraph": "e406ca88e8a80d7b",
        f"{_BAR_PLOT}:OWBarPlot": "31dfe3b4857d0247",
    },
    "widgets/owcloudlineplot.py: OWCloudLinePlot": {
        f"{_LINE_PLOT}:LinePlotStyle": "8a6e6ff3e8ccb884",
        f"{_LINE_PLOT}:LinePlotViewBox": "0934fee715194653",
        f"{_LINE_PLOT}:ProfileGroup": "3d6aab810d3e830d",
        f"{_LINE_PLOT}:OWLinePlot": "9f781a2173a3c49a",
    },
    "protocol/contingency.py: ChiSquare": {
        f"{_SIEVE}:ChiSqStats": "5a1f8bf734dd13aa",
    },
    "server/ops/plot_scores.py: MosaicScores and SieveScores": {
        f"{_MOSAIC}:MosaicVizRank": "00639dcd57f25322",
        f"{_SIEVE}:SieveRank": "b34b68b905ab0a8f",
        f"{_SIEVE}:ChiSqStats": "5a1f8bf734dd13aa",
    },
    "widgets/vizrank.py: JobRanking": {
        f"{_VIZRANK}:VizRankDialog": "e952edfbe3d88c16",
        f"{_VIZRANK}:VizRankDialogAttrs": "0bdea3c72b7690c4",
        f"{_VIZRANK}:VizRankDialogAttrPair": "8cf932ce003299e2",
        f"{_VIZRANK}:VizRankDialogNAttrs": "eab6ff0ba9dca3db",
        f"{_MOSAIC}:MosaicVizRank": "00639dcd57f25322",
        f"{_SIEVE}:SieveRank": "b34b68b905ab0a8f",
    },
    "widgets/owcloudmosaicdisplay.py: OWCloudMosaicDisplay, and widgets/mosaic.py": {
        f"{_MOSAIC}:OWMosaicDisplay": "8846db92dc2c852c",
        f"{_MOSAIC}:get_conditional_distribution": "76146d3e12620723",
    },
    "widgets/owcloudsievediagram.py: OWCloudSieveDiagram": {
        f"{_SIEVE}:OWSieveDiagram": "ee0e695015ff269f",
    },
    "server/ops/heat_map.py, and server/ops/row_merging.py": {
        f"{_HEAT_MAP}:OWHeatMap": "d904f3ad235c711b",
        f"{_HEAT_MAP}:RowPart": "cfb212d960dd7542",
        f"{_HEAT_MAP}:ColumnPart": "7b88e9e88dc8c0a4",
        f"{_HEAT_MAP}:kmeans_compress": "32450aff71ea3d2e",
        f"{_HEAT_MAP}:join_elided": "27bfb799d457155d",
        f"{_HEAT_MAP}:aggregate": "577777d7802e0859",
        f"{_HEAT_MAP}:agg_join_str": "4db2f676c2985d5c",
        "Orange.preprocess.preprocess:SklImpute": "bb54efe0b42d4160",
        "Orange.statistics.util:nanmode": "8c05f2aa2604a5d3",
    },
    "widgets/owcloudheatmap.py: OWCloudHeatMap, and widgets/heat_map.py": {
        f"{_HEAT_MAP}:OWHeatMap": "d904f3ad235c711b",
        f"{_HEAT_MAP}:GraphicsView": "63b743f60696904f",
        f"{_HEAT_MAP}:color_annotation_data": "4e18c0740cdfe73f",
        f"{_HEAT_MAP}:colorize": "4a7725c641f75ecd",
        f"{_HEAT_MAP}:split_domain": "d5270b65c3f51e21",
        f"{_HEAT_MAP_GRID}:HeatmapGridWidget": "1244792e38db43fc",
        f"{_HEAT_MAP_GRID}:GradientColorMap": "370337f32342dabb",
    },
    "protocol/recipes/selection.py: Crossing": {
        f"{_LINE_PLOT}:ccw": "1ce13268ac57d468",
        f"{_LINE_PLOT}:intersects": "28c3ff0f0f4a7738",
        f"{_LINE_PLOT}:line_intersects_profiles": "a74aa44b2da94923",
        f"{_LINE_PLOT}:LinePlotViewBox": "0934fee715194653",
    },
    "widgets/selection.py: set_change": {
        f"{_BAR_PLOT}:BarPlotGraph.select_by_indices": "f8342753de0a8c52",
        f"{_LINE_PLOT}:LinePlotGraph.select": "408ff4c8e9c8466e",
    },
    "server/ops/stats/density.py: density_stats and its functions": {
        f"{_VIOLIN_PLOT}:fit_kernel": "ac50371d39e4eec7",
        f"{_VIOLIN_PLOT}:ViolinItem": "4663445465c39453",
        f"{_VIOLIN_PLOT}:BoxItem": "415bda25387d6c60",
    },
    "server/ops/stats/anova.py: anova_stats": {
        f"{_VIOLIN_PLOT}:OWViolinPlot.apply_value_var_sorting": "86580f1b1f1250a0",
        f"{_VIOLIN_PLOT}:OWViolinPlot.apply_group_var_sorting": "59776707309997a5",
    },
    "widgets/point_selection.py: OWCloudPointsViewer": {
        f"{_PROJECTION}:OWDataProjectionWidget.send_data": "6b30b198e0bb8be4",
        f"{_PROJECTION}:OWDataProjectionWidget._get_selected_data": "f47c1949dac0d1c0",
        f"{_PROJECTION}:OWDataProjectionWidget._get_annotated_data": "62f59bd6185b4c75",
        f"{_SCATTER_GRAPH}:OWScatterPlotBase.select_by_rectangle": "7f05f4f558d8b6b0",
        f"{_SCATTER_GRAPH}:OWScatterPlotBase.select_by_click": "9ec2642ad6f5cf6d",
        f"{_SCATTER_GRAPH}:OWScatterPlotBase.unselect_all": "30c51a363aa60e8e",
        f"{_SCATTER_GRAPH}:OWScatterPlotBase.update_selection_colors": "611440b1e83ea474",
    },
    "server/ops/project.py: the project job": {
        f"{_FREEVIZ_FORCES}": "974d67324c52bfa7",
        f"{_FREEVIZ}:run_freeviz": "1e4e74ea00276804",
        "Orange.projection.radviz:RadViz": "9d90888469f06dd8",
        f"{_LINEAR_PROJECTION}:OWLinearProjection": "590a49e77e7f6e1f",
        f"{_PROJECTION}:OWAnchorProjectionWidget": "afd876d958fef36b",
    },
    "server/ops/pair_forces.py: PairForces": {
        f"{_FREEVIZ_FORCES}.forces_regression": "60d4ee43b980795d",
        f"{_FREEVIZ_FORCES}.forces_classification": "adaf54ae9fe3d08c",
        f"{_FREEVIZ_FORCES}.gradient": "11e86153495bf3a7",
        f"{_FREEVIZ_FORCES}.freeviz_gradient": "2db8d10703f8a65e",
    },
    "server/ops/projection_scores.py: LinearProjectionScores and RadvizScores": {
        f"{_LINEAR_PROJECTION}:LinearProjectionVizRank": "9e6ca9c92d8584e1",
        f"{_RADVIZ}:RadvizVizRank": "82832f24b9af3863",
    },
    "protocol/recipes/projected.py: ProjectedColumns": {
        f"{_PROJECTION}:OWDataProjectionWidget._get_projection_data": "4230641cf5520b39",
        f"{_PROJECTION}:OWDataProjectionWidget._get_projection_variables": "5e339e5710f33b14",
        f"{_PROJECTION}:OWAnchorProjectionWidget": "afd876d958fef36b",
    },
    "widgets/projections.py: OWCloudProjectionWidget and ProjectionRanking": {
        f"{_PROJECTION}:OWProjectionWidgetBase": "4c19af567e9eaf07",
        f"{_PROJECTION}:OWDataProjectionWidget": "0c1ead9a7358a92d",
        f"{_PROJECTION}:OWAnchorProjectionWidget": "afd876d958fef36b",
        f"{_LINEAR_PROJECTION}:LinearProjectionVizRank": "9e6ca9c92d8584e1",
        f"{_RADVIZ}:RadvizVizRank": "82832f24b9af3863",
    },
    "widgets/projection_graph.py": {
        f"{_SCATTER_GRAPH}:OWScatterPlotBase": "fcbb2e57e4027dc2",
        "Orange.widgets.visualize.utils.component:OWGraphWithAnchors": "b24e1fce0fde36b4",
        f"{_LINEAR_PROJECTION}:OWLinProjGraph": "f8b160b1c03d2439",
        f"{_RADVIZ}:OWRadvizGraph": "d15504763c55ebc5",
        f"{_FREEVIZ}:OWFreeVizGraph": "c9910efff435621a",
    },
    "widgets/color_regions.py: the image, from all points instead of a sample": {
        "Orange.widgets.utils.classdensity:class_density_image": "2aa4f4a86b6cf7bf",
        "Orange.widgets.utils.classdensity:compute_density": "b30ae8fe5ac8b9a5",
    },
    "widgets/owcloudlinearprojection.py: OWCloudLinearProjection": {
        f"{_LINEAR_PROJECTION}:OWLinearProjection": "590a49e77e7f6e1f",
    },
    "widgets/owcloudradviz.py: OWCloudRadviz": {
        f"{_RADVIZ}:OWRadviz": "c03e676ee58534b2",
    },
    "widgets/owcloudfreeviz.py: OWCloudFreeViz": {
        f"{_FREEVIZ}:OWFreeViz": "46dcf3bb5c0fb088",
        f"{_FREEVIZ}:run_freeviz": "1e4e74ea00276804",
    },
    "widgets/owclouddatatable.py: OWCloudDataTable's selection": {
        f"{_TABLE}:OWTable.update_selection": "9037e975d3d18135",
        f"{_TABLE}:OWTable.commit": "f2aacdb228918eca",
    },
    "server/ops/rank.py: method_scores and scorer_scores": {
        f"{_RANK}:get_method_scores": "b3cec0b202a23523",
        f"{_RANK}:get_scorer_scores": "2b1870262143e94f",
    },
    "server/expressions.py: the stand-ins for Feature Constructor's classes": {
        f"{_FEATURE_CONSTRUCTOR}:__ALLOWED": "77d58fef28dbe103",
        f"{_FEATURE_CONSTRUCTOR}:__GLOBALS": "0f5383de118cd322",
        f"{_FEATURE_CONSTRUCTOR}:make_lambda": "d111114377543298",
        f"{_FEATURE_CONSTRUCTOR}:FeatureFunc": "141380dc2b0d74d0",
        f"{_FEATURE_CONSTRUCTOR}:MappingTransformCast": "1a197c002408ed34",
        f"{_FEATURE_CONSTRUCTOR}:cast_datetime": "eb8562d77de74859",
        f"{_FEATURE_CONSTRUCTOR}:DateTimeCast": "e49c6ced5ce850be",
    },
    "server/expressions.py: the stand-ins for Create Class's classes": {
        f"{_CREATE_CLASS}:map_by_substring": "f5566cb2bd034e21",
        f"{_CREATE_CLASS}:_EqHashMixin": "f443f59cbbdd8018",
        f"{_CREATE_CLASS}:ValueFromStringSubstring": "aa0f273b7c439665",
        f"{_CREATE_CLASS}:ValueFromDiscreteSubstring": "a9ba82e499692224",
    },
    "protocol/silhouettes.py: the distances with categories and missing values": {
        "Orange.distance.base:FittedDistance.get_discrete_stats": "5e343b8705b10831",
        "Orange.distance.base:FittedDistance.fit_rows": "521767bd5d5528fe",
        f"{_DISTANCE}:EuclideanRowsModel": "88959840568417fc",
        f"{_DISTANCE}:Euclidean.get_continuous_stats": "6b93900ea3bb2107",
        f"{_DISTANCE}:ManhattanRowsModel": "eaebf04cc286923a",
        f"{_DISTANCE}:Manhattan.get_continuous_stats": "ab17a836b3dd4cf0",
        f"{_DISTANCE}:Cosine": "641497e3e42873d1",
    },
    "protocol/recipes/silhouette.py: SilhouetteColumn": {
        f"{_SILHOUETTE}:OWSilhouettePlot._ensure_matrix": "ef551f44c0f47015",
        f"{_SILHOUETTE}:OWSilhouettePlot._update": "63b4ffff4c4255b3",
        f"{_SILHOUETTE}:OWSilhouettePlot.commit": "13633824e52fa0a8",
    },
    "widgets/owcloudsilhouetteplot.py: the choices and what they do": {
        f"{_SILHOUETTE}:OWSilhouettePlot.__init__": "9959aaa6291aac30",
        f"{_SILHOUETTE}:OWSilhouettePlot._set_distances": "5482fa4a7a53ca1d",
        f"{_SILHOUETTE}:OWSilhouettePlot._setup_control_models": "98ab41919fcb0295",
        f"{_SILHOUETTE}:OWSilhouettePlot._replot": "5b9eb82f4d44d9d3",
        f"{_SILHOUETTE}:OWSilhouettePlot._update_annotations": "2bf417ce4b6bf9b5",
        f"{_SILHOUETTE}:OWSilhouettePlot._set_bar_height": "38559e5d51a8db75",
        f"{_SILHOUETTE}:OWSilhouettePlot._update_avg_silhouette": "ccfb2234548ff4a5",
        f"{_SILHOUETTE}:OWSilhouettePlot.send_report": "8a4a97fac0e392fb",
    },
    "protocol/recipes/venn.py: the rows, the columns and their names": {
        f"{_VENN}:OWVennDiagram._hashes": "5e41d5dd8d0d9f13",
        f"{_VENN}:OWVennDiagram._itemsForInput": "a9d8e82cf2be4e5e",
        f"{_VENN}:OWVennDiagram._createItemsets": "512b29b2b7cae9b5",
        f"{_VENN}:OWVennDiagram.merge_data": "2c41a5d266ec0366",
        f"{_VENN}:OWVennDiagram.extract_columnwise": "8f36f0db4883a856",
        f"{_VENN}:OWVennDiagram.curry_merge": "152f72428a5f964a",
        f"{_VENN}:OWVennDiagram.arrays_equal_rows": "3594b6cec2971f1d",
        f"{_VENN}:OWVennDiagram.arrays_equal_cols": "bb4750892f6c6047",
        f"{_VENN}:OWVennDiagram.create_from_columns": "5877ce3dbc547740",
        f"{_VENN}:OWVennDiagram.extract_rowwise": "210864a42047d998",
        f"{_VENN}:OWVennDiagram.get_indices": "1c75f1f925199b76",
        f"{_VENN}:OWVennDiagram.get_indices_to_match_by": "9fdc56d5a1fb2296",
        f"{_VENN}:OWVennDiagram.create_from_rows": "7c77338f0521f5a5",
        f"{_VENN}:OWVennDiagram.expand_table": "c21079e9e9fd92f6",
        f"{_VENN}:OWVennDiagram.extract_rowwise_duplicates": "d35df86f26f405db",
        f"{_VENN}:OWVennDiagram.get_disjoint": "b9db2768d3e72ce1",
    },
    "widgets/owcloudvenndiagram.py: the choices, the diagram and the outputs": {
        f"{_VENN}:OWVennDiagram.__init__": "d285265b44eed5fe",
        f"{_VENN}:OWVennDiagram._resize": "f814db475ecdcb3d",
        f"{_VENN}:OWVennDiagram.insertData": "a283a45899000e15",
        f"{_VENN}:OWVennDiagram.handleNewSignals": "f82216be38c2cb87",
        f"{_VENN}:OWVennDiagram._intersection_string_attrs": "9b81fc472d7b7b0f",
        f"{_VENN}:OWVennDiagram._all_domains_same": "ca3de635da17d5a4",
        f"{_VENN}:OWVennDiagram._setInterAttributes": "ddbc5ca2e5c8ebfe",
        f"{_VENN}:OWVennDiagram._createDiagram": "1de430813ca3f4cb",
        f"{_VENN}:OWVennDiagram._on_selectionChanged": "555af9579d5417e5",
        f"{_VENN}:OWVennDiagram._on_matching_changed": "1f5dbcfcdf5a55c6",
        f"{_VENN}:OWVennDiagram.commit": "a1f33616a0850412",
    },
    "widgets/silhouette.py: RowsPlot, ProfilePlot and SilhouetteView": {
        f"{_SILHOUETTE}:OWSilhouettePlot._update_scene_rect": "69f340c7034359fc",
        f"{_SILHOUETTE}:SilhouettePlot.setScores": "2dd43bd4587e22cb",
        f"{_SILHOUETTE}:SilhouettePlot._SilhouettePlot__setup": "51a3a4e8aa1ef40f",
        f"{_SILHOUETTE}:SilhouettePlot.event": "d7f71f6bade213a6",
        f"{_SILHOUETTE}:SilhouettePlot.keyPressEvent": "e77cc7d5eba1af62",
        f"{_SILHOUETTE}:SilhouettePlot.mousePressEvent": "60b88be493d48ad4",
        f"{_SILHOUETTE}:SilhouettePlot.mouseMoveEvent": "9fc3c69b0f4ec38a",
        f"{_SILHOUETTE}:SilhouettePlot.mouseReleaseEvent": "723936d6c5abfc9b",
        f"{_SILHOUETTE}:SilhouettePlot._SilhouettePlot__selectionIndices": "12b57fd9de16f4f4",
        f"{_SILHOUETTE}:BarPlotItem": "97317be3a6caa7cc",
    },
    "server/ops/distance_cells.py: the columns that label rows, and the texts": {
        f"{_DISTANCE_MATRIX}:OWDistanceMatrix.set_distances": "d4e8563a9d7fa300",
        f"{_DISTANCE_MATRIX}:OWDistanceMatrix._choose_label": "029097d8a1b9a4c4",
        f"{_DISTANCE_MATRIX}:OWDistanceMatrix._update_labels": "5fc1721e7be70add",
        f"{_DISTANCE_MAP}:OWDistanceMap.set_items": "25473394d2b5a06b",
        f"{_DISTANCE_MAP}:OWDistanceMap._update_labels": "a662a49baef269d1",
    },
    "server/ops/distance_items.py: order_distances": {
        f"{_DISTANCE_MAP}:OWDistanceMap._cluster_tree": "8d3aadb043db28ee",
        f"{_DISTANCE_MAP}:OWDistanceMap._ordered_cluster_tree": "c57c0458bbf2cc16",
        f"{_DISTANCE_MAP}:OWDistanceMap._update_ordering": "37a40314af5b09b7",
        "Orange.clustering.hierarchical:dist_matrix_linkage": "d9ce972c3847f5ac",
        "Orange.clustering.hierarchical:dist_matrix_clustering": "2d1fcf43b6279073",
        "Orange.clustering.hierarchical:optimal_leaf_ordering": "7702d126af10c6d3",
    },
    "widgets/distances_viewer.py: the labels and their contexts": {
        f"{_DISTANCE_MATRIX}:DistanceMatrixContextHandler": "a2ab8537e4a6dddf",
        f"{_DISTANCE_MATRIX}:OWDistanceMatrix.set_distances": "d4e8563a9d7fa300",
        f"{_DISTANCE_MAP}:OWDistanceMap.set_items": "25473394d2b5a06b",
    },
    "widgets/distance_matrix_view.py: CellsModel and MatrixView": {
        f"{_DISTANCE_MODEL}:DistMatrixModel": "9d630e4e3016b601",
        f"{_DISTANCE_MODEL}:DistMatrixView": "056cda97a32f7dee",
    },
    "server/ops/distance_transform.py: the formulas": {
        "Orange.data.util:scale": "3fb40d1b2bc59ffd",
    },
    "widgets/owclouddistancetransformation.py: OWCloudDistanceTransformation": {
        f"{_DISTANCE_TRANSFORMATION}:OWDistanceTransformation": "c85adb9f1a102c68",
    },
    "server/distance_reader.py: read_distances": {
        f"{_DISTANCE_FILE}.from_file": "b46d3e6984e16b62",
        f"{_DISTANCE_FILE}._from_dst": "015ec228103cd8b9",
        f"{_DISTANCE_FILE}.auto_symmetricized": "d5c335f7f0fafb9a",
        f"{_DISTANCE_SHEET}:read_matrix": "95dc5cf134ab6ef9",
        f"{_DISTANCE_SHEET}:_get_labels": "e86ac4034af24e90",
        f"{_DISTANCE_SHEET}:_matrix_from_cells": "ee77b73429a01b8f",
    },
    "server/distance_writer.py: file_labels, write_distances": {
        f"{_DISTANCE_FILE}._save_dst": "982f3e47a6c21cee",
        f"{_DISTANCE_FILE}._trivial_labels": "4c6a37293c2a040c",
        f"{_DISTANCE_FILE}.get_labels": "5949059331220830",
        f"{_DISTANCE_SHEET}:write_matrix": "441ad87660e13938",
    },
    "widgets/owclouddistancefile.py, widgets/owcloudsavedistancematrix.py": {
        "Orange.widgets.unsupervised.owdistancefile:OWDistanceFile": "5a3dd9ab1d19c4f8",
        "Orange.widgets.unsupervised.owsavedistances:OWSaveDistances": "1688db89e8ccfe3c",
    },
    "widgets/owclouddistancematrix.py: OWCloudDistanceMatrix": {
        f"{_DISTANCE_MATRIX}:OWDistanceMatrix.__init__": "954044cb84e8ddcc",
        f"{_DISTANCE_MATRIX}:OWDistanceMatrix.commit": "e0aa5e74614db00d",
        f"{_DISTANCE_MATRIX}:OWDistanceMatrix._get_selection": "6ebb796a14ce62ea",
        f"{_DISTANCE_MATRIX}:OWDistanceMatrix.send_report": "d7f3539dbd3b448d",
    },
    "widgets/distance_map.py: MapImage, TreeImage and DistanceMapView": {
        f"{_DISTANCE_MAP}:DistanceMapItem": "4cf790038146092f",
        f"{_DISTANCE_MAP}:OWDistanceMap.__init__": "081c377e4b19f369",
        f"{_DISTANCE_MAP}:OWDistanceMap._setup_scene": "523fc0e913050c9e",
        f"{_DISTANCE_MAP}:OWDistanceMap._set_labels": "190927d361fd4df8",
        f"{_DISTANCE_MAP}:TextList": "e860e3660be17baf",
        "Orange.widgets.utils.dendrogram:DendrogramWidget": "2eb31df20a32b503",
    },
    "widgets/owclouddistancemap.py: OWCloudDistanceMap": {
        f"{_DISTANCE_MAP}:OWDistanceMap.set_distances": "8cddc20769075ab1",
        f"{_DISTANCE_MAP}:OWDistanceMap._color_map": "461fa425c42bcba5",
        f"{_DISTANCE_MAP}:OWDistanceMap._update_color": "d8184c7d6af12dd3",
        f"{_DISTANCE_MAP}:OWDistanceMap._invalidate_selection": "99259cbfd4fc13af",
        f"{_DISTANCE_MAP}:OWDistanceMap.commit": "8d928ef04f49707e",
        f"{_DISTANCE_MAP}:OWDistanceMap.send_report": "34e17dfd5c01eebe",
    },
    "server/ops/pca.py: the components, and protocol/principal_components.py": {
        "Orange.projection.pca:PCA": "b6433813dfcd7ee6",
        "Orange.preprocess.preprocess:Normalize": "b2ec3aa4c2b1328c",
        "Orange.preprocess.normalize:Normalizer": "bc82e6823a446732",
        "Orange.preprocess.preprocess:SklImpute": "bb54efe0b42d4160",
        "Orange.preprocess.preprocess:Continuize": "ef9ec5815fd3115b",
        f"{_PCA}:OWPCA._create_projector": "c29ffe8b17128781",
    },
    "widgets/owcloudpca.py: OWCloudPCA": {
        f"{_PCA}:MAX_COMPONENTS": "ad57366865126e55",
        f"{_PCA}:LINE_NAMES": "844511968ff0eb6d",
        f"{_PCA}:OWPCA.__init__": "dab995e7e2329417",
        f"{_PCA}:OWPCA.set_data": "beb232676cd306dd",
        f"{_PCA}:OWPCA.on_done": "da883c4ba6331d92",
        f"{_PCA}:OWPCA._setup_plot": "dfc834682da69fb3",
        f"{_PCA}:OWPCA._on_cut_changed": "6a436062bb0f2250",
        f"{_PCA}:OWPCA._update_selection_component_spin": "0fb84db11ad64ffe",
        f"{_PCA}:OWPCA._update_selection_variance_spin": "5599b57b4b0d28b5",
        f"{_PCA}:OWPCA._nselected_components": "c581ac099862ea48",
        f"{_PCA}:OWPCA._update_axis": "fcb779d08c458921",
        f"{_PCA}:OWPCA.commit": "782c23d3075a085d",
        f"{_PCA}:OWPCA.send_report": "5e7d959817dc6905",
    },
    "protocol/correlations.py, server/ops/correlations.py: the columns, numbers and order": {
        f"{_CORRELATIONS}:CorrelationRank.compute_score": "8161512b7ed58411",
        f"{_CORRELATIONS}:CorrelationRank.iterate_states_by_feature": "34db0a38cab010b6",
        f"{_CORRELATIONS}:OWCorrelations.set_data": "d7800e10ccf32aaf",
        f"{_CORRELATIONS}:OWCorrelations.set_actual_data": "ecd4ff09653bde8e",
        "Orange.preprocess.remove:has_at_least_two_values": "7ad47741927f8da6",
        "Orange.preprocess.preprocess:SklImpute": "bb54efe0b42d4160",
        "Orange.statistics.util:FDR": "48bbac74846cbb27",
        "Orange.widgets.visualize.utils:VizRankDialogAttrPair.iterate_states": "90e5338297d9fd6a",
    },
    "widgets/owcloudcorrelations.py: OWCloudCorrelations": {
        f"{_CORRELATIONS}:CorrelationType": "9c6fb9158fe622e2",
        f"{_CORRELATIONS}:CorrelationRank.row_for_state": "fbf5a880fef591bb",
        f"{_CORRELATIONS}:CorrelationRank.bar_length": "c6b31d4eec495086",
        f"{_CORRELATIONS}:OWCorrelations.__init__": "11629e390d1fe592",
        f"{_CORRELATIONS}:OWCorrelations._vizrank_select": "d3fa02e4cad3952b",
        f"{_CORRELATIONS}:OWCorrelations.commit": "f039fa3c850f0088",
        f"{_CORRELATIONS}:OWCorrelations.send_report": "2e1555ffb652e4f7",
        "Orange.widgets.visualize.utils:VizRankDialogAttrPair": "7f4f4ff1cd18eb49",
    },
    "server/ops/stats/pair_counts.py: the counts": {
        f"{_CORRESPONDENCE}:burt_table": "8b78dcedc0f7fe7d",
        "Orange.data.table:Table._compute_contingency": "05d75c94a359105d",
    },
    "widgets/owcloudcorrespondenceanalysis.py: analyze, OWCloudCorrespondenceAnalysis": {
        f"{_CORRESPONDENCE}:correspondence": "fcbc197d72c98195",
        f"{_CORRESPONDENCE}:CA": "aa3a0842dd7bf314",
        f"{_CORRESPONDENCE}:ScatterPlotItem": "d35cf3c1010fbafc",
        f"{_CORRESPONDENCE}:OWCorrespondenceAnalysis.__init__": "9a857365d7548b2e",
        f"{_CORRESPONDENCE}:OWCorrespondenceAnalysis.set_data": "9ac5bc7dfdc40422",
        f"{_CORRESPONDENCE}:OWCorrespondenceAnalysis._var_changed": "4f8d97ff0ecb2935",
        f"{_CORRESPONDENCE}:OWCorrespondenceAnalysis.update_XY": "17c34eaf0d07a0b8",
        f"{_CORRESPONDENCE}:OWCorrespondenceAnalysis._setup_plot": "f04a20c3a25054df",
        f"{_CORRESPONDENCE}:OWCorrespondenceAnalysis._update_info": "441344e39b995980",
        f"{_CORRESPONDENCE}:OWCorrespondenceAnalysis.commit": "1e96700ab0bf2d6e",
        f"{_CORRESPONDENCE}:OWCorrespondenceAnalysis.send_report": "6708d9202fd4b8be",
    },
    "server/ops/outliers.py, protocol/recipes/outliers.py: the rows, the columns": {
        f"{_OUTLIERS}:run": "eaae002486ae56b3",
        f"{_DETECTION}:_CachedTransform": "bddfdb43cc729423",
        f"{_DETECTION}:_Transformer": "0326ebaf7eac54a4",
        f"{_DETECTION}:_OutlierModel": "e4ea29e5d271994d",
        f"{_DETECTION}:_OutlierLearner": "aa16901eceee0fd5",
        f"{_DETECTION}:_TransformerMahalanobis": "dfb4ce89ab17c10e",
        "Orange.base:SklLearner.preprocess": "1d4f16eff8ba43ea",
        "Orange.base:SklLearner._get_sklparams": "f9716ea20966ba3b",
        "Orange.preprocess.preprocess:SklImpute": "bb54efe0b42d4160",
    },
    "server/ops/outlier_methods.py, robust_covariance.py, outlier_factor.py: the methods": {
        f"{_DETECTION}:OneClassSVMLearner": "fe9bd1aec4e3c8e0",
        f"{_DETECTION}:EllipticEnvelopeClassifier": "0d05ca32afba9b18",
        f"{_DETECTION}:EllipticEnvelopeLearner": "5dc2bd25dc49a3d9",
        f"{_DETECTION}:LocalOutlierFactorLearner": "db2a604286f50cd0",
        f"{_DETECTION}:IsolationForestLearner": "36fb1b78c79d2165",
    },
    "widgets/owcloudoutliers.py: OWCloudOutliers": {
        f"{_OUTLIERS}:ParametersEditor": "5d827ffc28369b2c",
        f"{_OUTLIERS}:SVMEditor": "f272f681008f5a35",
        f"{_OUTLIERS}:CovarianceEditor": "a9aa6e0d648f9914",
        f"{_OUTLIERS}:LocalOutlierFactorEditor": "f22a542db24cbd88",
        f"{_OUTLIERS}:IsolationForestEditor": "1fd80dfe5113df27",
        f"{_OUTLIERS}:OWOutliers._init_editors": "4306c20b7d8a76ef",
        f"{_OUTLIERS}:OWOutliers.set_data": "b47893d70fcbdd42",
        f"{_OUTLIERS}:OWOutliers.enable_controls": "aa843b89fa4f3676",
        f"{_OUTLIERS}:OWOutliers.commit": "ad41c9e509b432c1",
        f"{_OUTLIERS}:OWOutliers.on_done": "8de255996cd34a1f",
        f"{_OUTLIERS}:OWOutliers.send_report": "6a826aea69461221",
    },
    "widgets/owcloudneighbors.py: OWCloudNeighbors": {
        f"{_NEIGHBORS}.__init__": "50934f3ab203b9c6",
        f"{_NEIGHBORS}.set_data": "5ac2bfbe88d469c5",
        f"{_NEIGHBORS}.set_ref": "0c9118d25eea52ad",
        f"{_NEIGHBORS}.compute_distances": "d6017ea57dc9edee",
        f"{_NEIGHBORS}.commit": "7481c0440281d2f7",
    },
    "server/ops/neighbors.py, protocol/recipes/neighbors.py: the rows, their order": {
        f"{_NEIGHBORS}.compute_distances": "d6017ea57dc9edee",
        f"{_NEIGHBORS}._compute_indices": "ee8ee47001ecdc8b",
        f"{_NEIGHBORS}._data_with_similarity": "f08f416b35e6eb2b",
    },
    "server/ops/neighbor_distances.py: the distances": {
        "Orange.distance.base:FittedDistance.fit": "856cc326da5721f9",
        "Orange.distance.base:FittedDistance.get_discrete_stats": "5e343b8705b10831",
        "Orange.distance.base:FittedDistance.fit_rows": "521767bd5d5528fe",
        "Orange.distance.base:FittedDistanceModel.continuous_columns": "31f4dbc79f7f966e",
        "Orange.distance.base:FittedDistanceModel.discrete_columns": "42d6ad244ee2a4c5",
        "Orange.distance.base:DistanceModel.__call__": "92511cd4bea42e51",
        f"{_DISTANCE}:EuclideanRowsModel": "88959840568417fc",
        f"{_DISTANCE}:Euclidean": "6ccda208b1eca4f5",
        f"{_DISTANCE}:ManhattanRowsModel": "eaebf04cc286923a",
        f"{_DISTANCE}:Manhattan": "5385e71b1522cf17",
        f"{_DISTANCE}:Cosine": "641497e3e42873d1",
        f"{_DISTANCE}:JaccardModel": "bc07be81557c579f",
        f"{_DISTANCE}:Jaccard": "7802202ba57f0a53",
        f"{_DISTANCE}:CorrelationDistanceModel": "fc43b5df00e5e5c2",
        f"{_DISTANCE}:SpearmanModel": "ec8a90c69d096165",
        f"{_DISTANCE}:_spearmanr2": "d17b4621d0e26c70",
        f"{_DISTANCE}:_corrcoef2": "a4de8e55d5d3d069",
        f"{_DISTANCE}:PearsonModel": "033ed03ba3474a8d",
        f"{_DISTANCE}:Mahalanobis": "f034c1cdeba75a9d",
        f"{_DISTANCE}:MahalanobisModel": "e2d6a853d7ff54ac",
        f"{_DISTANCE}:Hamming": "ef72707946ff12dd",
        f"{_DISTANCE}:HammingRowsModel": "638acedc0fb3e966",
        "Orange.preprocess.preprocess:RemoveNaNColumns": "c023f7d1232047cc",
        "Orange.preprocess.preprocess:Impute": "f6ea78dc51d35083",
        "Orange.preprocess.impute:Average": "70132ea34c1770b5",
    },
    "widgets/owclouddbscan.py: OWCloudDBSCAN": {
        f"{_DBSCAN}:OWDBSCAN.__init__": "b8b66a2227c300e8",
        f"{_DBSCAN}:OWDBSCAN.check_data_size": "7d543eef95604af0",
        f"{_DBSCAN}:OWDBSCAN.set_data": "435d5d7d19ae9e6e",
        f"{_DBSCAN}:OWDBSCAN._compute_and_plot": "091c59ccb9747c82",
        f"{_DBSCAN}:OWDBSCAN._plot_graph": "75d987f9fadba65b",
        f"{_DBSCAN}:OWDBSCAN._find_nearest_dist": "9f2f258b59acb3fc",
        f"{_DBSCAN}:OWDBSCAN._eps_changed": "674d043cbab8666a",
        f"{_DBSCAN}:OWDBSCAN._on_cut_changed": "77f4268f5c15b8da",
        f"{_DBSCAN}:OWDBSCAN._metirc_changed": "b5e2e5ea3daa0ba7",
        f"{_DBSCAN}:OWDBSCAN._min_samples_changed": "63834f3d61bf5400",
        f"{_DBSCAN}:OWDBSCAN._on_normalize_changed": "c26421cb26f32ce3",
    },
    "server/ops/dbscan.py, density_clusters.py, protocol/recipes/clusters.py: the clusters": {
        f"{_DBSCAN}:DEFAULT_CUT_POINT": "14be4b45f18e0d8c",
        f"{_DBSCAN}:EPS_BOTTOM_LIMIT": "312b95ee5a344d2f",
        f"{_DBSCAN}:get_kth_distances": "18bf56f6b4501b21",
        f"{_DBSCAN}:OWDBSCAN.cluster": "366ad7d613dceafc",
        f"{_DBSCAN}:OWDBSCAN._compute_cut_point": "97baddf5aac1d3c7",
        f"{_DBSCAN}:OWDBSCAN._preprocess_data": "ee51f529bca151b1",
        f"{_DBSCAN}:OWDBSCAN.send_data": "61d410cb8f6b74ab",
        "Orange.clustering.dbscan:DBSCAN": "5d28643f75ff4792",
    },
    "widgets/owcloudlouvainclustering.py: OWCloudLouvainClustering": {
        f"{_LOUVAIN}:OWLouvainClustering.__init__": "084016c6ba9817e2",
        f"{_LOUVAIN}:OWLouvainClustering.set_data": "978d46ff00ed04d9",
        f"{_LOUVAIN}:OWLouvainClustering._apply_pca_changed": "13a8204b38cb8145",
        f"{_LOUVAIN}:OWLouvainClustering._set_modified": "309dadb20e71d4e1",
        f"{_LOUVAIN}:OWLouvainClustering.send_report": "2f92052270aa231d",
    },
    "server/ops/louvain.py, protocol/recipes/clusters.py: the graph, the clusters": {
        f"{_LOUVAIN}:METRICS": "85671d2a1c67a8a2",
        f"{_LOUVAIN}:OWLouvainClustering._preprocess_data": "113b84913ba89319",
        f"{_LOUVAIN}:OWLouvainClustering._send_data": "ab2cd2d048239531",
        f"{_LOUVAIN}:run_on_data": "cfc7738e3bd157c1",
        f"{_LOUVAIN}:run_on_graph": "5c803c99719a0a40",
    },
    "server/ops/communities.py: python-louvain's method, with Orange's graph": {
        "Orange.clustering.louvain:jaccard": "464ee6c83890607c",
        "Orange.clustering.louvain:matrix_to_knn_graph": "a6f8fe2b60d0f9cf",
        "Orange.clustering.louvain:LouvainMethod.fit_graph": "0045062423609509",
        f"{_COMMUNITIES}:best_partition": "fb6a22b8ed882856",
        f"{_COMMUNITIES}:generate_dendrogram": "73d08b00b910f638",
        f"{_COMMUNITIES}:partition_at_level": "7b6f224671503132",
        f"{_COMMUNITIES}:induced_graph": "0b8986afc32c69d3",
        f"{_COMMUNITIES}:__renumber": "7fbf5e5bda6c17de",
        f"{_COMMUNITIES}:__one_level": "c8f0ce188cb66d8b",
        f"{_COMMUNITIES}:__neighcom": "1205c1f11362f537",
        f"{_COMMUNITIES}:__remove": "53885659025726e4",
        f"{_COMMUNITIES}:__insert": "9d80132448005b1e",
        f"{_COMMUNITIES}:__modularity": "dcc0012e909c4e99",
        f"{_COMMUNITIES}:__randomize": "704893196d4431c2",
    },
    "widgets/owcloudmanifoldlearning.py: OWCloudManifoldLearning": {
        f"{_MANIFOLD}:ManifoldParametersEditor": "bbdcfd11c91a8bc4",
        f"{_MANIFOLD}:TSNEParametersEditor": "acb6fdcf01108afd",
        f"{_MANIFOLD}:MDSParametersEditor": "a90dd14b05d91dd6",
        f"{_MANIFOLD}:IsomapParametersEditor": "46048528e432583f",
        f"{_MANIFOLD}:LocallyLinearEmbeddingParametersEditor": "a55bc99dc71f30b5",
        f"{_MANIFOLD}:SpectralEmbeddingParametersEditor": "c29f2379a3905c2e",
        f"{_MANIFOLD}:OWManifoldLearning.__init__": "f891aec979b000de",
        f"{_MANIFOLD}:OWManifoldLearning.commit": "738dae797131a6bc",
        f"{_MANIFOLD}:OWManifoldLearning.get_method_parameters": "863f3eb769616f46",
        f"{_MANIFOLD}:OWManifoldLearning.send_report": "9974eb4e0ba96018",
    },
    "server/ops/manifold_methods.py, graph_embeddings.py, protocol/recipes/embedding.py": {
        f"{_MANIFOLD}:OWManifoldLearning._create_output_table": "2fe7e3ad609ef19b",
        f"{_EMBEDDINGS}:MDS": "603c563721defc2b",
        f"{_EMBEDDINGS}:Isomap": "93f797f265c7a0b2",
        f"{_EMBEDDINGS}:LocallyLinearEmbedding": "22ce6971bfdc6e91",
        f"{_EMBEDDINGS}:SpectralEmbedding": "b9dd6ad1e3b34802",
        f"{_EMBEDDINGS}:TSNE": "e8302a44c45cde56",
    },
    "widgets/owcloudselforganizingmap.py, widgets/map_view.py": {
        f"{_SOM}:SomView": "e06fc95960e39e07",
        f"{_SOM}:PieChart": "b90dea2bef16e2cd",
        f"{_SOM}:ColoredCircle": "f75a52c14f970132",
        f"{_SOM}:OWSOM.__init__": "57814186d1cb1fd6",
        f"{_SOM}:OWSOM.set_data": "a8a5c638b2d6c05a",
        f"{_SOM}:OWSOM.recompute_dimensions": "9a84c8f4ad8ecd19",
        f"{_SOM}:OWSOM.on_auto_dimension_changed": "48f54d55539fdeaf",
        f"{_SOM}:OWSOM.on_selection_change": "fe89532d7a281ef0",
        f"{_SOM}:OWSOM.on_selection_move": "87436f1d5a4582af",
        f"{_SOM}:OWSOM.on_selection_mark_change": "f05e88e570a024b1",
        f"{_SOM}:OWSOM.redraw_selection": "114545fb9f7f89ac",
        f"{_SOM}:OWSOM.redraw_grid": "06147397b73dbc90",
        f"{_SOM}:OWSOM._redraw": "c1760b32d8bd3f94",
        f"{_SOM}:OWSOM._draw_same_color": "ebc155eedb094958",
        f"{_SOM}:OWSOM._draw_pie_charts": "47eaffdf45be4430",
        f"{_SOM}:OWSOM._draw_colored_circles": "4b9a36132acf297f",
        f"{_SOM}:OWSOM._tooltip": "e9b992784aa95f50",
        f"{_SOM}:OWSOM._bin_names": "061c6c52c642c40e",
        f"{_SOM}:OWSOM.rescale": "952c182f82ea823c",
        f"{_SOM}:OWSOM.create_legend": "1f3a22a7f6539f0c",
        f"{_SOM}:OWSOM.send_report": "f84e4b80c1fa46c9",
    },
    "server/ops/som.py, batch_som.py, protocol/recipes/map_cells.py": {
        "Orange.projection.som:SOM": "bdb1ce4343703b45",
        f"{_SOM}:N_ITERATIONS": "27badc983df1780b",
        f"{_SOM}:OWSOM._recompute_som": "eec4cafa2b4269aa",
        f"{_SOM}:OWSOM.set_color_bins": "4ca224b8e4581772",
        f"{_SOM}:OWSOM.update_output": "83c50a3ea53c6a36",
        f"{_SOM}:SomSharedValueCompute.__call__": "edba27f43629179d",
    },
    "server/preprocessors.py: RemoveNumeric": {
        "Orange.widgets.data.owpreprocess:_NoneDisc": "0fb6116f6037dce2",
    },
    "server/rules.py: RuleLearner, RuleClassifier": {
        f"{_RULES}:CustomRuleClassifier": "2d90f9fb0e39736e",
        f"{_RULES}:CustomRuleLearner": "0b67d4d04c2089b2",
    },
    "server/ops/viewer_data.py: nomogram_data; data/viewer_data.py": {
        f"{_NOMOGRAM}.reconstruct_domain": "e19eb03e21624f1d",
        f"{_NOMOGRAM}.calculate_log_reg_coefficients": "541e18524c549e33",
        f"{_NOMOGRAM}._init_feature_marker_values": "2f2fe7ef8aa72084",
        f"{_FOREST}.set_rf": "c121783962b845f3",
        f"{_FOREST}.commit": "31b576b9b7fa6fe6",
        "Orange.utils.tree.skltreeadapter:SklTreeAdapter.get_indices": "14b576bd03e8644d",
    },
    "server/ops/evaluate.py: Evaluation; widgets/owcloudtestandscore.py": {
        f"{_TEST_AND_SCORE}.set_train_data": "344481b96911e20c",
        f"{_TEST_AND_SCORE}.set_test_data": "f29113669f1336d8",
        f"{_TEST_AND_SCORE}._OWTestAndScore__update": "70058b975e704921",
        f"{_TEST_AND_SCORE}.update_stats_model": "a8ecf78734967fb1",
    },
    "server/ops/validate.py: Validation": {
        f"{_PARAMETER_FITTER}:_search": "4768bd6b4d928fc1",
        f"{_PARAMETER_FITTER}:_validate": "f0ef8396920839f7",
    },
    "server/ops/permute.py: Permutations": {
        f"{_PERMUTATION_PLOT}:permutation": "3d91491f17ebe8f9",
        f"{_PERMUTATION_PLOT}:_correlation": "592e63eed4f4e06f",
        f"{_PERMUTATION_PLOT}:_validate": "a272ad923b28d7e8",
    },
    "gui/assistant_layout.py: _curves": {
        "orangecanvas.canvas.items.linkitem:LinkItem._LinkItem__updateCurve": "6bee61871e440bc0",
    },
    "server/ops/stacking.py: train_folds": {
        "Orange.ensembles.stack:StackedLearner": "d70abb5cde279276",
    },
}


def orange_version() -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", short_version)[:2])


def fingerprint(name: str) -> str:
    """A short hash of the source of Orange's function or class ``name``, or
    of the value of a module's variable (a dict by its keys, without the
    names of ``math``, which differ between Python versions)."""
    module, _, qualname = name.partition(":")
    obj = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    if getattr(obj, "decorated", False):  # by Orange's gui.deferred
        obj = inspect.getclosurevars(obj.call).nonlocals["func"]
    if getattr(obj, "__name__", "") == "summarize_wrapper":  # by an input's decorator
        obj = inspect.getclosurevars(obj).nonlocals["method"]
    if inspect.isclass(obj) or inspect.isroutine(obj):
        text = inspect.getsource(obj)
    elif isinstance(obj, dict):
        text = repr(sorted(key for key in obj if not hasattr(math, key)))
    else:
        text = repr(obj)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@pytest.mark.skipif(
    orange_version() < FOLLOWS, reason=f"the copies follow Orange {FOLLOWS[0]}.{FOLLOWS[1]}"
)
@pytest.mark.parametrize("copy", COPIES)
def test_followed_orange_code_is_unchanged(copy):
    changed = [name for name, recorded in COPIES[copy].items() if fingerprint(name) != recorded]
    assert not changed, (
        f"{copy} follows Orange code that Orange {short_version} changed: {', '.join(changed)}. "
        "Update the copy, then record the new fingerprints (python tests/test_orange_copies.py)."
    )


if __name__ == "__main__":
    for copy, followed in COPIES.items():
        print(f"    {copy!r}: {{")
        for name in followed:
            print(f"        {name!r}: {fingerprint(name)!r},")
        print("    },")
