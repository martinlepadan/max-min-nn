# Figure captions

> Note of 19 December 2026: these two figures and their captions date from an earlier state of the
> project and do not appear in the report. The script that produced them, `descriptives.py`, has
> been removed; the README says where to find it.

*Text to copy as is under each figure of the report. The figures are produced by
`descriptives.py`; the `.pdf` files are vector graphics and should be preferred to the `.png`.*

## Figure 1: `fig1_loss_plateaus.pdf`

**Figure 1. The loss of a max-min network is piecewise flat: the derivative is zero on 75% of the
interval and the information is concentrated at the breakpoints.** Top panel: mean squared error
as a function of the certainty $B$ of one unit of the minimal V2 network fitted on the V1 dataset,
all other parameters being frozen, measured on 30 real training observations. The curve has 2
strictly constant plateaus (highlighted in gray), separated by breakpoints (vertical lines) where
it stops being differentiable. It is not a staircase: it is continuous, and between two plateaus
it is smooth. On the range where the clause wins the maximum with $B$ below its degree of
satisfaction, the prediction is $B$ and the error is $(B-y)^2$, a parabola. Bottom panel: the
reason for the plateaus, which is the number of observations for which the clause wins the maximum
of the head. A clause that wins none does not influence the output, and so does not influence the
loss. The clause plotted is the one whose profile has the most plateaus among the 31 candidate
clauses of the head: it is therefore the most favorable case for a gradient method. Over all the
clauses, the derivative is zero on 100% of the interval at the median. A gradient is therefore zero
almost everywhere, and where it is not, it points to a breakpoint rather than to a stationary
point: the optimization is over a discrete configuration, not over a continuous direction. This is
what rules out gradient descent and justifies the analytical resolution that was chosen.

## Figure 2: `fig2_bcw_distributions.pdf`

**Figure 2. Distributions of the nine BCW features by class: the features are discriminating,
skewed and rich in extreme values.** Box plots (Tukey's rule: whiskers at 1.5 × interquartile
range, points beyond plotted individually) of the nine cytological features of the Breast Cancer
Wisconsin dataset, on the 683 complete observations, split between benign tumors (n = 444, white
boxes) and malignant ones (n = 239, gray boxes). All features are measured on the same ordinal
scale from 1 to 10. The benign distributions are strongly concentrated on the value 1, hence the
large number of extreme points in Tukey's sense, which here are legitimate observations and not
data-entry errors. The malignant distributions are spread over the whole scale. The overlap
between classes is small for uniformity of cell size and shape, and large for mitoses.
