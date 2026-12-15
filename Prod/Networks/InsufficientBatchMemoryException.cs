using System;
using System.Runtime.CompilerServices;

[assembly: InternalsVisibleTo("CancelMemoryTests")]
[assembly: InternalsVisibleTo("SharpNetWebApplication")]

namespace SharpNet.Networks
{
    internal sealed class InsufficientBatchMemoryException : Exception
    {
        internal InsufficientBatchMemoryException(ulong freeBytes)
            : base($"Insufficient memory for one sample (free={freeBytes} bytes, reserve={Network.MemoryReserveBytes} bytes).")
        {
        }
    }
}
