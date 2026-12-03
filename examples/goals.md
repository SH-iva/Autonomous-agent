# Example goals to try

1. Research + deliverable (web search, fetch, write):
   python -m autonomous_agent "Research the 3 most popular open-source vector databases, compare them on license, language and key features, and write a comparison table to comparison.md"

2. Data / code task (run_python, self-verification):
   python -m autonomous_agent "Write a Python script primes.py that prints the first 50 primes, run it, and save the output to primes.txt. Verify the output is correct."

3. Environment perception (acts on files it finds):
   mkdir -p workspace && printf "name,score\nA,10\nB,25\nC,17\n" > workspace/scores.csv
   python -m autonomous_agent "Inspect the files in the workspace, work out what they contain, and write a short analysis.md with the mean, max and which row has the max."

4. Recovery from failure: give a goal with a deliberately hard step
   python -m autonomous_agent "Find the current stable Python version from python.org and write it to python_version.txt"
