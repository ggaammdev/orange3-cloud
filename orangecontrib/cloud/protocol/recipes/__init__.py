"""Recipes that the add-on sends for the machine to fit on all rows, a module
per family.

A recipe is an Orange ``Preprocess``. A Cloud widget records it on a cloud
table as the step ``("preprocess", recipe)``, and the machine fits it on all
rows of the table with Orange's own code (the ``derive`` job). Cloud
Preprocess sends recipes from Orange's Preprocess widget, and Cloud Purge
Domain sends Orange's own ``Remove``. Where Orange has no recipe for what a
widget does, the Cloud widget sends one defined here, because both sides use
them:

* :mod:`.discretize`: ``DiscretizeColumns`` (Cloud Discretize);
* :mod:`.categories`: ``ColumnCategories`` (Cloud Categories);
* :mod:`.create_class`: ``CreateClass`` (Cloud Create Class);
* :mod:`.selection`: ``SelectedRows`` and ``AnnotatedRows``, the outputs of a
  selection in a Cloud viewer, with ``RowsAt``, a filter of rows by position,
  ``RowsAtOrder``, the same in an order that another job left on the machine, and
  ``Crossing``, one of rows whose lines in a line plot cross those of the user;
* :mod:`.concatenate`: ``Concatenate``, the rows of several tables (Cloud
  Concatenate);
* :mod:`.impute`: ``ImputeColumns``, a method for each column's missing values
  (Cloud Impute);
* :mod:`.sampling`: ``Sample`` and ``ShuffledValues``, random rows and shuffled
  values with a seed (Cloud Data Sampler, Cloud Randomize);
* :mod:`.unique`: ``UniqueRows``, one row of each group of equal rows (Cloud
  Unique);
* :mod:`.group_by`: ``GroupBy``, a row for each group of rows, with aggregated
  values (Cloud Group By);
* :mod:`.pivot`: ``PivotTable``, ``WithoutTotals`` and ``GroupedData``, aggregated
  values for each pair of values of two columns (Cloud Pivot Table);
* :mod:`.aggregate`: ``AggregatedColumn``, a column from the values of others
  (Cloud Aggregate Columns);
* :mod:`.split`: ``SplitColumn``, a column for each value in a text or
  categorical column (Cloud Split), and the classes of Orange's Split where
  Orange's can't be used;
* :mod:`.reshape`: ``Melt``, a row for each value, and ``Transpose``, the rows as
  columns (Cloud Melt, Cloud Transpose);
* :mod:`.merge`: ``MergeData``, the columns of two tables side by side (Cloud
  Merge Data);
* :mod:`.data_index`: ``ByDataIndex``, the rows that are also in another table
  (Cloud Select by Data Index);
* :mod:`.instance`: ``CreatedInstance``, a row with given values, and
  ``WithInstance``, the table with that row (Cloud Create Instance);
* :mod:`.silhouette`: ``SilhouetteColumn``, how well each row fits into its cluster
  (Cloud Silhouette Plot);
* :mod:`.projected`: ``ProjectedColumns``, the coordinates of a projection (Cloud Linear
  Projection, Cloud Radviz, Cloud FreeViz);
* :mod:`.components`: ``ComponentColumns``, the principal components (Cloud PCA);
* :mod:`.outliers`: ``OutlierRows`` and ``OutlierColumns``, the rows that a job found to
  be outliers, or the others, and all rows with a column that says which (Cloud Outliers);
* :mod:`.neighbors`: ``NeighborRows``, the rows that are nearest to the reference rows, with
  their distances (Cloud Neighbors);
* :mod:`.clusters`: ``DensityColumns`` and ``CommunityColumn``, the clusters that a job
  found (Cloud DBSCAN, Cloud Louvain Clustering);
* :mod:`.embedding`: ``EmbeddingColumns``, the places that a job found for the rows in a few
  dimensions (Cloud Manifold Learning);
* :mod:`.map_cells`: ``MapRows``, the rows in some cells of a self-organizing map, or in all
  of them, with the cell of each (Cloud Self-Organizing Map);
* :mod:`.venn`: ``VennRows`` and ``VennColumns``, what the selected regions of a Venn
  diagram have, and ``match_rows``, which rows of several tables are the same (Cloud
  Venn Diagram);
* :mod:`.other_tables`: ``TablesRecipe``, the base class of recipes that use
  more tables than the one they are a step of;
* :mod:`.found`: ``UsesFound``, for a recipe that needs what a job found for each row and
  left on the machine;
* :mod:`.learned`: ``LearnedFormula``, the formula of a column whose values come
  from something large that was learned from the data, which stays on the machine;
* :mod:`.value_counts`: a column's values and their counts on all rows, which
  ``ColumnCategories``, ``CreateClass`` and the ``values`` statistics share;
* :mod:`.groups`: ``Groups``, the rows of each group and functions of their
  values, for all groups at once;
* :mod:`.workers`: ``Workers``, how the machine lets a recipe work side by side;
* :mod:`.new_rows`: ``new_row_ids``, the IDs of rows that a recipe makes.

A recipe's result must depend only on the recipe and on its tables: the machine
may drop a derived table to make room, and fits the recipe again when a widget
needs the table. So a recipe that draws random numbers holds their seed, and one
that makes new rows gives them the IDs of ``new_row_ids``. If it can't promise the
same result, as with a learner of the user's, it has ``repeatable = False``, and the
machine keeps the table.

A recipe may also have:

* ``result_share(data)``, the size of its result as a share of the table's, or
  ``result_bytes(data)``, all the memory it needs, for the machine's check before
  it runs; without them it counts a copy of the table;
* ``prepare_bytes(data)``, the memory that ``result_bytes(data)`` itself needs,
  if it has to compute something large to find out; checked first;
* ``size_reason``, set by ``result_bytes(data)``: a sentence that says what makes
  the result large, for the message when it doesn't fit;
* ``progress_text``, for one that works through the columns, or in
  other parts: a message with ``{column}`` and ``{columns}``. It is then called with
  a second argument, ``progress(i, n)``, to call before each of them;
* ``parallel_parts(data)``, for one that can work on several parts at once: how many,
  and the memory that each needs. It is then called with ``at_once``, as many as the
  machine has cores and memory for, and with ``workers``, which runs a function for a
  part in a process of its own that ends when the job is cancelled;
* ``with_objects(objects)``, if it uses something else that a job left on the machine,
  such as distances: it gives the recipe with the object in the place of its ID, or as
  it is if the object is gone, and then refuses the table when it is called;
* ``new_columns = True``, if its result's columns aren't those of the table, also
  where they have the same names: ``preprocessed()`` then doesn't give them the
  colors and labels that the columns got on the user's computer;
* ``messages``, set while it runs: texts for the user about what only the data
  could tell. The widget finds them in the table that ``preprocessed()`` returns.

A recipe that refuses the table raises ``RecipeError``
(:mod:`orangecontrib.cloud.protocol.errors`) with a message for the user.

A new family of recipes is a new module here. It needs no registration: a
recipe travels as a pickle, which names its class and module. So a recipe
never goes into a widget's settings, which stay in workflow files when a
class moves or changes: save plain values, and make the recipe from them.
(The machine always runs the add-on's own version, so the recorded steps and
the keys of their results on the machine can hold recipes.)

Orange's widget modules need Qt, which the machine doesn't have, so the few
functions with which the widgets do these things are repeated here
(``tests/test_orange_copies.py`` names them).

Unlike the rest of :mod:`orangecontrib.cloud.protocol`, these modules need
Orange (both sides have it), so the package doesn't import them. Like the
rest, they import nothing from the add-on and no Qt.
"""
