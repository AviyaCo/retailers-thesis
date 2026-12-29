cd /data/home/aviyac/retailers_experiment
P="nice -n 19 /data/home/aviyac/ap_env/bin/python -B -u -W ignore comparison/fresh_test_20261230/run.py"
$P fit-knn --workers 2 && $P control --workers 14; echo "exit $?"
