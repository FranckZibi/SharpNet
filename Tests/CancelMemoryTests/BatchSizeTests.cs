using System;
using SharpNet.Networks;
using Xunit;

namespace CancelMemoryTests
{
    /// <summary>Exercises the automatic batch calculation without a GPU.</summary>
    public class BatchSizeTests
    {
        /// <summary>Checks insufficient budgets and the advisory limit for explicit training batches.</summary>
        /// <param name="free">Available memory in bytes.</param>
        [Theory]
        [InlineData(0UL)]
        [InlineData(1_540_000_000UL)]
        [InlineData(1_999_999_999UL)]
        [InlineData(2_000_000_000UL)]
        [InlineData(2_000_000_001UL)]
        [InlineData(2_000_000_119UL)]
        public void InsufficientBudget(ulong free)
        {
            var error = Assert.Throws<InsufficientBatchMemoryException>(() => Network.ComputeBatchSize(100, free, 1));
            Assert.Contains($"free={free} bytes", error.Message);
            Assert.Equal(0, Network.ComputeBatchSize(100, free, 1, false));
        }

        /// <summary>Checks rounding, per-worker headroom and the Int32 limit.</summary>
        [Fact]
        public void Capacity()
        {
            Assert.Equal(1, Network.ComputeBatchSize(100, 2_000_000_120, 1));
            Assert.Equal(6, Network.ComputeBatchSize(100, 2_000_000_360, 2));
            Assert.Equal(8, Network.ComputeBatchSize(100, 2_000_000_840, 2));
            Assert.Equal(24, Network.ComputeBatchSize(100, 2_000_001_080, 3));
            Assert.Equal(2_147_483_640, Network.ComputeBatchSize(1, ulong.MaxValue, 2));
            Assert.Throws<InsufficientBatchMemoryException>(() => Network.ComputeBatchSize(ulong.MaxValue, ulong.MaxValue, 1));
            Assert.Throws<ArgumentOutOfRangeException>(() => Network.ComputeBatchSize(0, ulong.MaxValue, 1));
            Assert.Throws<ArgumentOutOfRangeException>(() => Network.ComputeBatchSize(100, ulong.MaxValue, 0));
        }
    }
}
