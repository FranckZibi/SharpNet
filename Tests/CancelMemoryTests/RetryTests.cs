using System;
using System.Collections.Generic;
using SharpNet.Networks;
using SharpNetWebApplication;
using SharpNetWebApplication.Models;
using Xunit;

namespace CancelMemoryTests
{
    /// <summary>Simulates GPU pressure on the computation thread with a virtual clock.</summary>
    public class RetryTests
    {
        private DateTime _now = new DateTime(2026, 12, 15, 11, 7, 33);
        private readonly List<string> _ids = new List<string> { "a", "b" };
        private readonly Dictionary<string, CancelIdentification> _cache = new Dictionary<string, CancelIdentification>();

        /// <summary>Creates pending requests in submission order.</summary>
        public RetryTests()
        {
            foreach (var id in _ids)
            {
                _cache[id] = new CancelIdentification { Id = id, StartComputationDate = _now };
            }
        }

        private bool Wait(int milliseconds)
        {
            Assert.Equal(250, milliseconds);
            Assert.All(_cache.Values, item => Assert.False(item.IsDone));
            _now = _now.AddMilliseconds(milliseconds);
            return false;
        }

        private static List<Tuple<string, double>> Predict()
        {
            return new List<Tuple<string, double>> { Tuple.Create("mint", 0.9), Tuple.Create("cad", 0.7) };
        }

        /// <summary>Rechecks capacity after each delay and publishes one completed record per ID.</summary>
        [Fact]
        public void Recovers()
        {
            var pending = _cache["a"];
            var free = new Queue<ulong>(new[] { 0UL, 1_540_000_000UL, 3_000_000_000UL });
            CancelBatch.Process(_ids, _cache, _ =>
            {
                Network.ComputeBatchSize(100, free.Dequeue(), 1);
                return Predict();
            }, Wait, () => _now);

            Assert.Empty(free);
            Assert.False(pending.IsDone);
            Assert.Equal(500, _cache["a"].ComputationTimeInMilliseconds);
            Assert.Equal("mint", _cache["a"].Prediction);
            Assert.Equal(0.7, _cache["b"].PredictionProbability);
            Assert.All(_ids, id =>
            {
                Assert.Equal(id, _cache[id].Id);
                Assert.True(_cache[id].IsDone);
                Assert.Null(_cache[id].Error);
            });
        }

        /// <summary>Includes queue time in the retry budget and allows fresh work afterwards.</summary>
        /// <param name="queuedMs">Time spent waiting for the worker.</param>
        /// <param name="expectedAttempts">Maximum number of predictions including the initial attempt.</param>
        [Theory]
        [InlineData(0, 9)]
        [InlineData(1750, 2)]
        [InlineData(2400, 1)]
        public void Exhaustion(int queuedMs, int expectedAttempts)
        {
            _now = _now.AddMilliseconds(queuedMs);
            int attempts = 0;
            CancelBatch.Process(_ids, _cache, _ =>
            {
                attempts++;
                throw new InsufficientBatchMemoryException(0);
            }, Wait, () => _now);
            Assert.Equal(expectedAttempts, attempts);
            Assert.All(_cache.Values, item =>
            {
                Assert.True(item.IsDone);
                Assert.Empty(item.Prediction);
                Assert.Equal(0, item.PredictionProbability);
                Assert.Equal("Insufficient GPU memory", item.Error);
            });

            _cache["next"] = new CancelIdentification { Id = "next", StartComputationDate = _now };
            CancelBatch.Process(new List<string> { "next" }, _cache, _ => new List<Tuple<string, double>> { Tuple.Create("cad", 1.0) }, Wait, () => _now);
            Assert.Equal("cad", _cache["next"].Prediction);
            Assert.Null(_cache["next"].Error);
        }

        /// <summary>A later request retains its own retry window after an older one times out.</summary>
        [Fact]
        public void MixedArrivalTimes()
        {
            _now = _now.AddMilliseconds(1900);
            _cache["b"].StartComputationDate = _now;
            CancelBatch.Process(_ids, _cache, first =>
            {
                if (first == 0)
                {
                    throw new InsufficientBatchMemoryException(0);
                }
                Assert.Equal(1, first);
                return new List<Tuple<string, double>> { Tuple.Create("cad", 0.8) };
            }, delay =>
            {
                Assert.True(_cache["a"].IsDone);
                Assert.False(_cache["b"].IsDone);
                _now = _now.AddMilliseconds(delay);
                return false;
            }, () => _now);
            Assert.Equal("Insufficient GPU memory", _cache["a"].Error);
            Assert.Equal("cad", _cache["b"].Prediction);
            Assert.Equal(250, _cache["b"].ComputationTimeInMilliseconds);
        }

        /// <summary>Interrupts the wait immediately on shutdown and leaves unrelated exceptions alone.</summary>
        [Fact]
        public void StopsWithoutRetrying()
        {
            int calls = 0;
            CancelBatch.Process(_ids, _cache, _ =>
            {
                calls++;
                throw new InsufficientBatchMemoryException(0);
            }, _ => true, () => _now);
            Assert.Equal(1, calls);
            Assert.All(_cache.Values, item => Assert.False(item.IsDone));
            Assert.Throws<InvalidOperationException>(() => CancelBatch.Process(_ids, _cache, _ => throw new InvalidOperationException(), Wait, () => _now));
            Assert.Equal(_cache["a"].StartComputationDate, _now);
        }
    }
}
