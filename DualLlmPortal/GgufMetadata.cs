using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;

namespace DualLlmPortal
{
    /// <summary>
    /// The few GGUF header fields the portal needs, read without loading the model.
    ///
    /// Only the front of the file is parsed, and for most models the walk stops at the first tokenizer
    /// key. That matters: the tokenizer arrays hold hundreds of thousands of strings, and the
    /// architecture's own keys all sit ahead of them, so a normal file is answered after a few
    /// kilobytes. A model that declares multi-token-prediction layers is read through to its tensor
    /// list, because only the list says whether those layers are really in the file.
    /// </summary>
    public sealed class GgufMetadata
    {
        public string Architecture { get; private set; } = "";

        /// <summary>
        /// The context length the model was trained for, or 0 when it could not be read. llama.cpp
        /// will run past this, but quality degrades, so it is the natural ceiling for the offered list.
        /// </summary>
        public uint TrainingContext { get; private set; }

        /// <summary>Experts per mixture-of-experts layer; 0 for a dense model.</summary>
        public uint ExpertCount { get; private set; }

        /// <summary>Experts the router activates per token; 0 for a dense model.</summary>
        public uint ExpertUsedCount { get; private set; }

        public bool IsMoe => ExpertCount > 0 && ExpertUsedCount > 0;

        /// <summary>Layers in the file, multi-token-prediction layers included.</summary>
        public uint BlockCount { get; private set; }

        public uint EmbeddingLength { get; private set; }

        /// <summary>Vocabulary size (token count), or 0 when absent from the header.</summary>
        public uint VocabSize { get; private set; }

        /// <summary>Total GGUF file size in bytes.</summary>
        public long FileSizeBytes { get; private set; }

        /// <summary>For a draft model that feeds on its target's hidden state: the target's embedding length.</summary>
        public uint OutputEmbeddingLength { get; private set; }

        /// <summary>Multi-token-prediction ("NextN") layers the header declares. The tensors can be missing.</summary>
        public uint PredictionLayers { get; private set; }

        /// <summary>
        /// True when the file holds the tensors of its own multi-token-prediction head. This, not
        /// <see cref="PredictionLayers"/>, decides whether "--spec-type draft-mtp" can run without a
        /// draft model: quantised copies often keep the key and drop the tensors, and llama-server then
        /// fails the whole launch.
        /// </summary>
        public bool HasBuiltInMtp { get; private set; }

        /// <summary>
        /// True for a file that holds only a multi-token-prediction head and none of the model it
        /// belongs to. It shares the main model's architecture name, so nothing else gives it away.
        /// </summary>
        public bool IsMtpSidecar { get; private set; }

        /// <summary>Size of the built-in multi-token-prediction layers, which llama.cpp only loads when they are used.</summary>
        public long PredictionLayerBytes { get; private set; }

        private uint _headCount, _headCountKv, _keyLength, _valueLength;

        /// <summary>
        /// Estimated bytes one token of context takes in an f16 KV cache, per layer. Layers that differ
        /// (sliding-window attention, varying head counts) are counted at the largest size.
        /// </summary>
        public double KvBytesPerTokenPerLayer
        {
            get
            {
                var perHead = _headCount > 0 ? EmbeddingLength / (double)_headCount : 0;
                var key = _keyLength > 0 ? _keyLength : perHead;
                var value = _valueLength > 0 ? _valueLength : perHead;
                var heads = _headCountKv > 0 ? _headCountKv : _headCount;
                return heads * (key + value) * 2;
            }
        }

        private const uint Magic = 0x46554747; // "GGUF", little-endian

        // GGUF value type tags, from ggml/src/gguf.cpp.
        private const uint TypeUint8 = 0, TypeInt8 = 1, TypeUint16 = 2, TypeInt16 = 3;
        private const uint TypeUint32 = 4, TypeInt32 = 5, TypeFloat32 = 6, TypeBool = 7;
        private const uint TypeString = 8, TypeArray = 9, TypeUint64 = 10, TypeInt64 = 11;
        private const uint TypeFloat64 = 12;

        /// <summary>
        /// Reads what it can and returns null only when the file is not a readable GGUF at all.
        /// A file whose keys are missing comes back with the corresponding fields left at their
        /// defaults rather than throwing -- every caller has a sane fallback for that.
        /// </summary>
        public static GgufMetadata? TryRead(string path)
        {
            var result = new GgufMetadata();
            try
            {
                using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite,
                                                  64 * 1024, FileOptions.SequentialScan);
                result.FileSizeBytes = stream.Length;
                using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);

                if (reader.ReadUInt32() != Magic)
                {
                    return null;
                }

                var version = reader.ReadUInt32();
                if (version < 2 || version > 3)
                {
                    // v1 used 32-bit lengths throughout. Nothing in this collection is v1, and guessing
                    // at a layout that might not match would produce silently wrong numbers.
                    return null;
                }

                var tensorCount = reader.ReadUInt64();
                var keyCount = reader.ReadUInt64();

                for (ulong i = 0; i < keyCount; i++)
                {
                    var key = ReadString(reader);
                    var type = reader.ReadUInt32();

                    if (key == "tokenizer.ggml.tokens" && type == TypeArray)
                    {
                        var elementType = reader.ReadUInt32();
                        var count = reader.ReadUInt64();
                        result.VocabSize = (uint)Math.Min(count, uint.MaxValue);
                        if (result.TrainingContext > 0 && result.PredictionLayers == 0)
                        {
                            return result;
                        }
                        SkipArrayElements(reader, elementType, count);
                        continue;
                    }

                    if (key.StartsWith("tokenizer.", StringComparison.Ordinal) &&
                        type == TypeArray &&
                        result.TrainingContext > 0 && result.PredictionLayers == 0)
                    {
                        return result;
                    }

                    if (key == "general.architecture" && type == TypeString)
                    {
                        result.Architecture = ReadString(reader);
                    }
                    else if (!result.TryTakeArchitectureKey(reader, key, type))
                    {
                        SkipValue(reader, type);
                    }
                }

                if (result.PredictionLayers > 0)
                {
                    result.ReadPredictionTensors(reader, tensorCount);
                }

                return result;
            }
            catch
            {
                // A truncated or unexpected file is a "no answer", never a crash: the caller falls
                // back to letting the user type a context size by hand. Fields read before the
                // surprise are still good.
                return result.TrainingContext > 0 ? result : null;
            }
        }

        /// <summary>Reads the value when <paramref name="key"/> is one of the wanted "{architecture}.*" keys.</summary>
        private bool TryTakeArchitectureKey(BinaryReader reader, string key, uint type)
        {
            if (Architecture.Length == 0 || !key.StartsWith(Architecture + ".", StringComparison.Ordinal))
            {
                return false;
            }

            switch (key[(Architecture.Length + 1)..])
            {
                case "context_length": TrainingContext = ReadUnsigned(reader, type); return true;
                case "expert_count": ExpertCount = ReadUnsigned(reader, type); return true;
                case "expert_used_count": ExpertUsedCount = ReadUnsigned(reader, type); return true;
                case "block_count": BlockCount = ReadUnsigned(reader, type); return true;
                case "embedding_length": EmbeddingLength = ReadUnsigned(reader, type); return true;
                case "embedding_length_out": OutputEmbeddingLength = ReadUnsigned(reader, type); return true;
                case "vocab_size": VocabSize = ReadUnsigned(reader, type); return true;
                case "nextn_predict_layers": PredictionLayers = ReadUnsigned(reader, type); return true;
                case "attention.head_count": _headCount = ReadUnsigned(reader, type); return true;
                case "attention.head_count_kv": _headCountKv = ReadUnsigned(reader, type); return true;
                case "attention.key_length": _keyLength = ReadUnsigned(reader, type); return true;
                case "attention.value_length": _valueLength = ReadUnsigned(reader, type); return true;
                default: return false;
            }
        }

        /// <summary>
        /// Walks the tensor list for the multi-token-prediction layers, which are the last
        /// <see cref="PredictionLayers"/> blocks. "blk.N.nextn.eh_proj.weight" on the first of them is
        /// the tensor llama.cpp itself looks for.
        /// </summary>
        private void ReadPredictionTensors(BinaryReader reader, ulong tensorCount)
        {
            if (PredictionLayers > BlockCount) return;

            var firstPredictionLayer = BlockCount - PredictionLayers;
            var headTensor = $"blk.{firstPredictionLayer}.nextn.eh_proj.weight";
            var tensors = new List<(ulong Offset, bool IsPrediction)>();
            var hasHead = false;
            var hasTrunk = false;

            for (ulong i = 0; i < tensorCount; i++)
            {
                var name = ReadString(reader);
                var dimensions = reader.ReadUInt32();
                Seek(reader, dimensions * 8L + 4);    // the shape, then the tensor type
                var offset = reader.ReadUInt64();

                var layer = LayerOf(name);
                hasHead |= name == headTensor;
                hasTrunk |= layer >= 0 && layer < firstPredictionLayer;
                tensors.Add((offset, layer >= firstPredictionLayer));
            }

            HasBuiltInMtp = hasHead && hasTrunk;
            IsMtpSidecar = hasHead && !hasTrunk;

            // Sizes are not stored; each tensor runs to the start of the next one. The last tensor in the
            // file has no next one and is left out, which costs nothing that matters to an estimate.
            var ordered = tensors.OrderBy(t => t.Offset).ToList();
            for (var i = 0; i + 1 < ordered.Count; i++)
            {
                if (ordered[i].IsPrediction)
                {
                    PredictionLayerBytes += (long)(ordered[i + 1].Offset - ordered[i].Offset);
                }
            }
        }

        /// <summary>The N in "blk.N.something", or -1 for a tensor that belongs to no layer.</summary>
        private static long LayerOf(string tensorName)
        {
            if (!tensorName.StartsWith("blk.", StringComparison.Ordinal)) return -1;
            var end = tensorName.IndexOf('.', 4);
            return end > 4 && long.TryParse(tensorName.AsSpan(4, end - 4), out var layer) ? layer : -1;
        }

        private static string ReadString(BinaryReader reader)
        {
            var length = reader.ReadUInt64();
            if (length > 64 * 1024)
            {
                // No legitimate metadata string is this long; treat it as a corrupt header rather
                // than trying to allocate whatever the file claims.
                throw new InvalidDataException("implausible GGUF string length");
            }

            return Encoding.UTF8.GetString(reader.ReadBytes((int)length));
        }

        /// <summary>
        /// Reads any of the integer types as a uint, since that is all the callers want. Some models
        /// store one value per layer; the largest is the one an estimate has to allow for.
        /// </summary>
        private static uint ReadUnsigned(BinaryReader reader, uint type)
        {
            if (type != TypeArray)
            {
                return ReadUnsignedScalar(reader, type);
            }

            var elementType = reader.ReadUInt32();
            var count = reader.ReadUInt64();
            uint largest = 0;
            for (ulong i = 0; i < count; i++)
            {
                largest = Math.Max(largest, ReadUnsignedScalar(reader, elementType));
            }
            return largest;
        }

        private static uint ReadUnsignedScalar(BinaryReader reader, uint type) => type switch
        {
            TypeUint8 => reader.ReadByte(),
            TypeInt8 => (uint)reader.ReadSByte(),
            TypeUint16 => reader.ReadUInt16(),
            TypeInt16 => (uint)reader.ReadInt16(),
            TypeUint32 => reader.ReadUInt32(),
            TypeInt32 => (uint)reader.ReadInt32(),
            TypeUint64 => (uint)reader.ReadUInt64(),
            TypeInt64 => (uint)reader.ReadInt64(),
            _ => throw new InvalidDataException($"unexpected GGUF type {type} for an integer field"),
        };

        private static void SkipValue(BinaryReader reader, uint type)
        {
            if (type == TypeArray)
            {
                var elementType = reader.ReadUInt32();
                var count = reader.ReadUInt64();
                SkipArrayElements(reader, elementType, count);
                return;
            }

            if (type == TypeString)
            {
                var length = reader.ReadUInt64();
                Seek(reader, (long)length);
                return;
            }

            Seek(reader, FixedSize(type));
        }

        private static void SkipArrayElements(BinaryReader reader, uint elementType, ulong count)
        {
            if (elementType == TypeString)
            {
                // Strings are variable length, so each one has to be stepped over individually.
                // This is the tokenizer vocabulary in practice.
                for (ulong i = 0; i < count; i++)
                {
                    var length = reader.ReadUInt64();
                    Seek(reader, (long)length);
                }
                return;
            }

            if (elementType == TypeArray)
            {
                // Nested arrays have no fixed stride, so there is nothing to seek past.
                throw new InvalidDataException("nested GGUF arrays are not supported");
            }

            Seek(reader, (long)count * FixedSize(elementType));
        }

        private static int FixedSize(uint type) => type switch
        {
            TypeUint8 or TypeInt8 or TypeBool => 1,
            TypeUint16 or TypeInt16 => 2,
            TypeUint32 or TypeInt32 or TypeFloat32 => 4,
            TypeUint64 or TypeInt64 or TypeFloat64 => 8,
            _ => throw new InvalidDataException($"unknown GGUF type {type}"),
        };

        private static void Seek(BinaryReader reader, long bytes)
            => reader.BaseStream.Seek(bytes, SeekOrigin.Current);
    }
}
