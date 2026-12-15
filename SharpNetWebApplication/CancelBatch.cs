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

        internal static void Process(List<string> ids, IDictionary<string, CancelIdentification> cache, Func<List<Tuple<string, double>>> predict,
            Func<int, bool> waitForStop, Func<DateTime> now)
        {
            var deadline = cache[ids[0]].StartComputationDate.AddMilliseconds(RetryBudgetMs);
            List<Tuple<string, double>> predictions = null;
            for (int attempt = 0; ; attempt++)
            {
                try
                {
                    predictions = predict();
                    if (attempt > 0)
                    {
                        Log.Info($"Cancel inference recovered after {attempt} retries.");
                    }
                    break;
                }
                catch (InsufficientBatchMemoryException error)
                {
                    if (attempt >= RetryBudgetMs / RetryDelayMs || now().AddMilliseconds(RetryDelayMs) > deadline)
                    {
                        Log.Warn($"Cancel inference failed after {attempt} retries for {ids.Count} images. {error.Message}");
                        break;
                    }
                    if (attempt == 0)
                    {
                        Log.Warn($"{error.Message} Retrying every {RetryDelayMs} ms.");
                    }
                    if (waitForStop(RetryDelayMs))
                    {
                        Log.Info("Cancel inference stopped during memory wait.");
                        return;
                    }
                }
            }

            for (int index = 0; index < ids.Count; index++)
            {
                var id = ids[index];
                var start = cache[id].StartComputationDate;
                var result = new CancelIdentification
                {
                    Id = id,
                    StartComputationDate = start,
                    IsDone = true,
                    Prediction = predictions?[index].Item1 ?? "",
                    PredictionProbability = predictions?[index].Item2 ?? 0,
                    Error = predictions == null ? "Insufficient GPU memory" : null,
                    ComputationTimeInMilliseconds = (int)(now() - start).TotalMilliseconds
                };
                Program.TotalMilliSecondsForAllRequests += result.ComputationTimeInMilliseconds;
                cache[id] = result;
                Log.Debug($"Identification of {id} : {result.Prediction} (proba:{Math.Round(100 * result.PredictionProbability, 1)}%)");
            }
        }
    }
}
