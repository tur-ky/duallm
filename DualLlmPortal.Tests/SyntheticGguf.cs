using System.Text;
using DualLlmPortal;

namespace DualLlmPortal.Tests;

/// <summary>Writes GGUF headers without any weights, for code that reads nothing else.</summary>
internal static class SyntheticGguf
{
    /// <summary>
    /// The bytes of a header. Values may be uint, string, int[] or string[]; keys are written in order.
    /// Tensors are 1000 bytes apart.
    /// </summary>
    public static byte[] Bytes(Dictionary<string, object> keys, string architecture = "llama", params string[] tensors)
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);

        writer.Write(0x46554747);
        writer.Write(3u);
        writer.Write((ulong)tensors.Length);
        writer.Write((ulong)keys.Count + 1);
        WriteKey("general.architecture", architecture);
        foreach (var (key, value) in keys) WriteKey(key, value);

        for (var i = 0; i < tensors.Length; i++)
        {
            WriteString(tensors[i]);
            writer.Write(2u);
            writer.Write(10ul);
            writer.Write(10ul);
            writer.Write(0u);
            writer.Write((ulong)i * 1000);
        }
        writer.Flush();
        return stream.ToArray();

        void WriteString(string text)
        {
            var bytes = Encoding.UTF8.GetBytes(text);
            writer.Write((ulong)bytes.Length);
            writer.Write(bytes);
        }

        void WriteKey(string key, object value)
        {
            WriteString(key);
            switch (value)
            {
                case uint number: writer.Write(4u); writer.Write(number); break;
                case string text: writer.Write(8u); WriteString(text); break;
                case int[] numbers:
                    writer.Write(9u); writer.Write(5u); writer.Write((ulong)numbers.Length);
                    foreach (var number in numbers) writer.Write(number);
                    break;
                case string[] texts:
                    writer.Write(9u); writer.Write(8u); writer.Write((ulong)texts.Length);
                    foreach (var text in texts) WriteString(text);
                    break;
                default: throw new ArgumentException(key);
            }
        }
    }

    public static GgufMetadata Read(Dictionary<string, object> keys, string architecture = "llama", params string[] tensors)
        => ReadBytes(Bytes(keys, architecture, tensors)) ?? throw new InvalidOperationException("the header was not readable");

    public static GgufMetadata? ReadBytes(byte[] bytes)
    {
        var path = Path.Combine(AppContext.BaseDirectory, $"synthetic-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, bytes);
        try { return GgufMetadata.TryRead(path); }
        finally { File.Delete(path); }
    }

    /// <summary>A model of 4 ordinary layers and one prediction layer, which is really in the file unless told otherwise.</summary>
    public static GgufMetadata WithPredictionHead(string architecture = "qwen35", bool tensorsPresent = true)
        => Read(
            new()
            {
                [$"{architecture}.block_count"] = 5u,
                [$"{architecture}.context_length"] = 262144u,
                [$"{architecture}.embedding_length"] = 4096u,
                [$"{architecture}.attention.head_count"] = 32u,
                [$"{architecture}.attention.head_count_kv"] = 8u,
                [$"{architecture}.nextn_predict_layers"] = 1u,
                ["tokenizer.ggml.tokens"] = new[] { "a", "b", "c" },
            },
            architecture,
            tensorsPresent
                ? new[] { "token_embd.weight", "blk.0.attn_q.weight", "blk.3.attn_q.weight", "blk.4.nextn.eh_proj.weight", "blk.4.attn_q.weight", "output.weight" }
                : new[] { "token_embd.weight", "blk.0.attn_q.weight", "blk.3.attn_q.weight", "output.weight" });

    /// <summary>A prediction head for a model of embedding length 2816, shipped as its own file.</summary>
    public static GgufMetadata Assistant()
        => Read(
            new()
            {
                ["gemma4-assistant.block_count"] = 4u,
                ["gemma4-assistant.context_length"] = 131072u,
                ["gemma4-assistant.embedding_length"] = 1024u,
                ["gemma4-assistant.embedding_length_out"] = 2816u,
                ["gemma4-assistant.nextn_predict_layers"] = 4u,
            },
            "gemma4-assistant", "nextn.pre_projection.weight", "nextn.post_projection.weight", "blk.0.attn_q.weight");
}
