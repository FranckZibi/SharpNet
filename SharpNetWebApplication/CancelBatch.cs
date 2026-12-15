using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using log4net;
using SharpNet.Networks;
using SharpNetWebApplication.Models;

[assembly: InternalsVisibleTo("CancelMemoryTests")]

namespace SharpNetWebApplication
{
    internal static class CancelBatch
    {
        private static readonly ILog Log = LogManager.GetLogger(typeof(CancelBatch));

        // StampExpert polls at 500 ms intervals through 2.5 seconds after submission.
        private const int RetryDelayMs = 250;
        private const int RetryBudgetMs = 2000;

        internal static void Process(List<string> ids, IDictionary<string, CancelIdentification> cache, Func<int, List<Tuple<string, double>>> predict,
            Func<int, bool> waitForStop, Func<DateTime> now)
        {
            // The queue is ordered by submission. Only retire the prefix whose polling budget has expired.
            int first = 0;
            int retries = 0;
            while (first < ids.Count)
            {
                List<Tuple<string, double>> predictions;
                try
                {
                    predictions = predict(first);
                }
                catch (InsufficientBatchMemoryException error)
                {
                    if (retries == 0)
                    {
                        Log.Warn($"{error.Message} Retry interval {RetryDelayMs} ms.");
                    }
                    var cutoff = now().AddMilliseconds(RetryDelayMs - RetryBudgetMs);
                    while (first < ids.Count && (retries >= RetryBudgetMs / RetryDelayMs || cache[ids[first]].StartComputationDate < cutoff))
                    {
                        Publish(cache, ids[first++], null, now());
                    }
                    if (first == ids.Count)
                    {
                        Log.Warn($"Cancel inference exhausted the retry budget after {retries} retries. {error.Message}");
                        return;
                    }
                    if (waitForStop(RetryDelayMs))
                    {
                        Log.Info("Cancel inference stopped during memory wait.");
                        return;
                    }
                    retries++;
                    continue;
                }

                if (retries > 0)
                {
                    Log.Info($"Cancel inference recovered after {retries} retries. {first} requests expired.");
                }
                for (int i = first; i < ids.Count; i++)
                {
                    Publish(cache, ids[i], predictions[i - first], now());
                }
                return;
            }
        }

        private static void Publish(IDictionary<string, CancelIdentification> cache, string id, Tuple<string, double> prediction, DateTime now)
        {
            var start = cache[id].StartComputationDate;
            var result = new CancelIdentification
            {
                Id = id,
                StartComputationDate = start,
                IsDone = true,
                Prediction = prediction?.Item1 ?? "",
                PredictionProbability = prediction?.Item2 ?? 0,
                Error = prediction == null ? "Insufficient GPU memory" : null,
                ComputationTimeInMilliseconds = (int)(now - start).TotalMilliseconds
            };
            Program.TotalMilliSecondsForAllRequests += result.ComputationTimeInMilliseconds;
            cache[id] = result;
            Log.Debug($"Identification of {id} : {result.Prediction} (proba:{Math.Round(100 * result.PredictionProbability, 1)}%)");
        }
    }
}
