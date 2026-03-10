"""Extract key I/O metrics from Darshan HTML reports."""
import re
import os
import html.parser

class TableExtractor(html.parser.HTMLParser):
    """Extract table data from HTML."""
    def __init__(self):
        super().__init__()
        self.in_th = False
        self.in_td = False
        self.current_th = ""
        self.current_td = ""
        self.data = {}
        self.current_key = None
        self.td_count = 0
        
    def handle_starttag(self, tag, attrs):
        if tag == "th":
            self.in_th = True
            self.current_th = ""
        elif tag == "td":
            self.in_td = True
            self.current_td = ""
            self.td_count += 1
            
    def handle_endtag(self, tag):
        if tag == "th":
            self.in_th = False
            self.current_key = self.current_th.strip()
            self.td_count = 0
        elif tag == "td":
            self.in_td = False
            if self.current_key and self.td_count == 1:
                self.data[self.current_key] = self.current_td.strip()
            
    def handle_data(self, data):
        if self.in_th:
            self.current_th += data
        elif self.in_td:
            self.current_td += data


def extract_metrics(filepath):
    """Extract metrics from a single Darshan HTML report."""
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    
    # Remove base64 images to make parsing faster
    content = re.sub(r'src=data:image/png;base64,[A-Za-z0-9+/=]+', 'src=""', content)
    
    parser = TableExtractor()
    parser.feed(content)
    
    return parser.data


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ranks = [1, 2, 4, 8, 32]
    
    print("=" * 80)
    print("DARSHAN REPORT METRICS EXTRACTION")
    print("=" * 80)
    
    for rank in ranks:
        filepath = os.path.join(base_dir, str(rank), f"run_{rank}_ranks.html")
        if not os.path.exists(filepath):
            print(f"\nFile not found: {filepath}")
            continue
            
        data = extract_metrics(filepath)
        
        print(f"\n{'=' * 60}")
        print(f"RANK {rank} - Key Metrics")
        print(f"{'=' * 60}")
        
        # Job info
        keys_of_interest = [
            "Job ID", "# Processes", "Run time (s)", 
            "Start Time", "End Time", "Command Line",
            # POSIX module
            "POSIX (ver=4) Module Data",
            "STDIO (ver=2) Module Data",
            "DXT_POSIX (ver=2) Module Data",
            "HEATMAP (ver=1) Module Data",
        ]
        
        print("\n--- Job Information ---")
        for key in keys_of_interest:
            if key in data:
                val = data[key]
                if len(val) > 100:
                    val = val[:100] + "..."
                print(f"  {key}: {val}")
        
        print("\n--- All Table Data ---")
        for key, val in data.items():
            if len(val) > 120:
                val = val[:120] + "..."
            print(f"  {key}: {val}")


if __name__ == "__main__":
    main()
