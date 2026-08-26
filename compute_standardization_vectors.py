
import argparse
import torch


parser = argparse.ArgumentParser()
parser.add_argument("--filename", help="name of the file from which to compute vector statistics", type=str, default=None)
parser.add_argument("--max_lines", help="maximum number of lines to consider", type=int, default=100000)
args = parser.parse_args()


############################################################################
# Compute mean
############################################################################

sum_vector = None
count_vectors = 0

fi = open(args.filename, "r")
first = True

for index, line in enumerate(fi):
    if index > args.max_lines:
        break

    if first:
        # We assume the file has a header line, which we skip
        first = False
        continue
    else:
        parts = line.strip().split("\t")

        # We assume that the vector is the last entry in each tab-separated line
        vector = torch.tensor([float(x) for x in parts[-1].split()])

        if sum_vector is None:
            sum_vector = vector
        else:
            sum_vector = sum_vector + vector

        count_vectors += 1

fi.close()

mean_vector = sum_vector/count_vectors




############################################################################
# Compute standard deviation
############################################################################

sum_squared_diffs = None
count_vectors = 0

fi = open(args.filename, "r")
first = True

for index,line in enumerate(fi):
    if index > args.max_lines:
        break

    if first:
        first = False
        continue
    else:
        parts = line.strip().split("\t")
        vector = torch.tensor([float(x) for x in parts[-1].split()])
        squared_diff = torch.pow(vector - mean_vector, 2)

        if sum_squared_diffs is None:
            sum_squared_diffs = squared_diff
        else:
            sum_squared_diffs += squared_diff

        count_vectors += 1

fi.close()

# Add a small constant to avoid dividing by zero
stddev_vector = torch.pow(sum_squared_diffs/count_vectors, 0.5) + 1e-10




############################################################################
# Save
############################################################################

fo = open(args.filename + ".stats", "w")
fo.write("statistic\tvector\n")
fo.write("mean\t" + " ".join([str(x) for x in mean_vector.tolist()]) + "\n")
fo.write("stddev\t" + " ".join([str(x) for x in stddev_vector.tolist()]) + "\n")




