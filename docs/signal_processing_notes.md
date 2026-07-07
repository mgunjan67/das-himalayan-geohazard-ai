# Signal Processing Notes

DAS arrays are treated as time x channel matrices. Preprocessing should normally
include non-finite replacement, demeaning, detrending, optional decimation,
bandpass filtering, and robust normalization.

Frequency bands are checked against Nyquist before use:

- Glacier runoff: 0.1-5 Hz when sampling allows.
- Landslide: 0.001-1 Hz when record duration and sampling allow.
- Icequake: 10-100 Hz when sampling allows.
- Seismic: 1-20 Hz.

Very low landslide bands require long records. A short event-classification HDF5
file may be useful for software tests but physically unable to resolve sub-mHz
or millihertz precursors.
