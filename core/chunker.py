import xxhash

class Chunker:
    def __init__(self, min_chunk=2048, avg_chunk=4096, max_chunk=8192):
        self.min_chunk = min_chunk
        self.avg_chunk = avg_chunk
        self.max_chunk = max_chunk
        
        # A simple mask for CDC. 
        # For average 4096 (2^12) byte chunks, we want the lower 12 bits to be 0
        self.mask = avg_chunk - 1  # 4095 or 0x0FFF

    def _hash_block(self, data: bytes) -> str:
        """Returns the xxhash hex digest of a byte block."""
        return xxhash.xxh64(data).hexdigest()
        
    def process_buffer(self, data: bytes):
        """
        Splits a byte buffer using Content-Defined Chunking (CDC) via a simple rolling hash.
        Yields tuples of (hash, data_block).
        """
        data_len = len(data)
        if data_len == 0:
            return
            
        offset = 0
        
        while offset < data_len:
            # We must output at least min_chunk bytes (if available)
            start = offset
            current_pos = start + self.min_chunk
            
            # Simple rolling hash approximation (not true Rabin for speed, but a modulus approach)
            # We look for a byte sequence where (sum(last_N_bytes) & mask) == 0
            # To keep it performant in Python, we'll scan looking for a specific byte modulus
            found_boundary = False
            
            while current_pos < data_len and (current_pos - start) < self.max_chunk:
                # Basic CDC: check if the byte at current position triggers our boundary condition
                # (This is a heavily simplified, fast CDC mock suitable for MVP)
                if (data[current_pos] * 31) & self.mask == 0:
                    found_boundary = True
                    break
                current_pos += 1
                
            if current_pos >= data_len:
                chunk = data[start:]
                offset = data_len
            else:
                chunk = data[start:current_pos]
                offset = current_pos
                
            yield self._hash_block(chunk), chunk

if __name__ == "__main__":
    chunker = Chunker()
    # Let's test with slightly varying data to see CDC in action
    data1 = b"Hello World! This is a test buffer." * 1000
    data2 = b"PREFIX_ADDED_" + data1  # CDC should find the same chunks after the prefix!
    
    chunks1 = list(chunker.process_buffer(data1))
    chunks2 = list(chunker.process_buffer(data2))
    
    print(f"Data 1 generated {len(chunks1)} chunks.")
    print(f"Data 2 generated {len(chunks2)} chunks.")
    
    # Check for shifted chunk survival (the beauty of CDC)
    hashes1 = {c[0] for c in chunks1}
    hashes2 = {c[0] for c in chunks2}
    
    common = hashes1.intersection(hashes2)
    print(f"Common chunks surviving offset shift: {len(common)} / {len(hashes1)}")
