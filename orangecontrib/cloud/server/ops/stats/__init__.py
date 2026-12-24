"""Statistics on all rows of a table (``POST /v1/tables/{id}/stats``), a
module per kind.

The Cloud viewers (Feature Statistics, Distributions, Box Plot, Violin Plot,
Line Plot, Scatter Plot, Mosaic Display, Sieve Diagram) show these numbers
instead of computing anything from the placeholder row.
Each kind computes what Orange's own widget computes, the same way, on all
rows of the table on the machine:

* :mod:`.basic`: per column, Orange's Feature Statistics: missing values,
  min, max, mean, median, mode and dispersion (coefficient of variation of
  numeric columns, entropy of categorical ones);
* :mod:`.distribution`: per column, counts per value (categorical) or per bin
  (numeric), optionally per value of a categorical ``group_by`` column. The
  bins are one of the binnings Orange's Distributions widget offers
  (``binning``), or 10 of equal width. Optionally a fitted curve per group;
* :mod:`.quantiles`: per column and group, the numbers of Orange's Box Plot and
  Line Plot;
* :mod:`.density`: per column and group, the density curve and the box of Orange's
  Violin Plot, and the values of a small table;
* :mod:`.anova`: the p-values by which Orange's Violin Plot orders its columns;
* :mod:`.histogram2d`: counts on a grid of two numeric columns, optionally
  per group (a scatter plot's density);
* :mod:`.contingency`: how many rows have each combination of the values of up to
  five columns (Orange's Mosaic Display and Sieve Diagram), numeric ones in the
  bins of these widgets;
* :mod:`.values`: per column, its values and how many rows have each, as Edit
  Domain and Create Class count them (Cloud Categories, Cloud Create Class):
  a categorical column's values, or the distinct values of a numeric or text
  column (at most :data:`~.values.MAX_VALUES`);
* :mod:`.regions`: the rows in regions that the user selected on a plot of all
  rows (a rectangle, a range of a violin's values), per group of the selection;
* :mod:`.shared_values`: how many values text columns of two tables have in
  common, as Merge Data counts them (Cloud Merge Data);
* :mod:`.unique`: which columns have a different value in each row, as Melt
  finds them (Cloud Melt).

:mod:`.columns` has what the kinds share, :mod:`.registration` lists them, and
:mod:`.route` answers the requests.

Writing a kind: add it to ``StatsKind`` in ``protocol/tables.py``, write a
module with its function, and list the module in :mod:`.registration`::

    @statistics(StatsKind.SOMETHING)
    def something_stats(table: Table, request: StatsRequest) -> dict[str, Any]:
        ...  # raise StatsError for a request that doesn't fit the table

Columns are indices into the table's Orange ``Domain``. The answer is a
pickled ``dict`` (``docs/api-v1.md`` lists its keys). The worker keeps the
last answers per table and request, so asking again costs nothing.
"""
