import Ultrafine.Guard.Interval
import Ultrafine.Guard.Dot
import Ultrafine.Guard.Sorted
import Ultrafine.Guard.TopK
import Ultrafine.Guard.Shift
import Ultrafine.Guard.Metric
import Ultrafine.Guard.Vertical
import Ultrafine.Guard.Wrap
import Ultrafine.Guard.Rrf
import Ultrafine.Guard.TieClass
import Ultrafine.Guard.MetricCheck
import Ultrafine.Guard.Keys
import Ultrafine.Guard.Streaming
import Ultrafine.Guard.Exact
import Ultrafine.Guard.Tight
import Ultrafine.Guard.Search
import Ultrafine.Guard.SearchCheck
import Ultrafine.Guard.Segments
import Ultrafine.Guard.Layers

/-! Soundness of the search engine: interval scores, top-k certificates, metric maps,
shifted-code kernels, RRF order, tie classes, and the result of a whole dense search. -/
