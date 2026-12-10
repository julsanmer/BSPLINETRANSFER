KPL/MK

\begindata

KERNELS_TO_LOAD = (
    'kernels/naif0012.tls'
    'kernels/de440s.bsp'
    'kernels/dionysus_2028_2045.bsp'
)

NAIF_BODY_NAME += ( 'DIONYSUS' )
NAIF_BODY_CODE += ( 20003671 )

\begintext

FASTTRANSFER 3671 Dionysus ephemeris meta-kernel.
The small-body SPK (JPL Horizons, object ID 20003671) covers 2028-01-01 to
2045-01-01, so departures up to 2034 with transfers up to 4000 days stay
inside the interval.  Pass --spice-target-name DIONYSUS (or 20003671).
