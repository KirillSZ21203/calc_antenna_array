BEGIN { OFS = "\t"; print "Element", "X", "Y" }
NR > 5 {print $1, $2 * 1e3, $3 * 1e3}
