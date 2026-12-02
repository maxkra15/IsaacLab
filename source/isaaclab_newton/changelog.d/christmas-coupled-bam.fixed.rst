* Fixed BAM servo initialization with coupled Newton solvers when one MJWarp entry owns all parent-model
  joints in unchanged order. Compact or reordered joint views remain unsupported.
* Included applied body wrenches in BAM's load-dependent friction calculation, so support from
  coupled solvers contributes to the actuator load without counting its own motor torque.
