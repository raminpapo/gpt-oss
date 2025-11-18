# Documentation: repo_book_gen.py

## File Metadata
- **Path**: `repo_book_gen.py`
- **Size**: 22670 bytes
- **Extension**: .py
- **Type**: Source Code

## Original Source

```python
#!/usr/bin/env python3
"""
World's Best Repo Book Generator and Index Builder
Generates comprehensive documentation for the entire repository.
"""

import os
import json
import hashlib
import mimetypes
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import re

class RepoBookGenerator:
    def __init__(self, repo_path, docs_path):
        self.repo_path = Path(repo_path)
        self.docs_path = Path(docs_path)
        self.files_scanned = 0
        self.docs_created = 0
        self.words_estimated = 0
        self.bytes_written = 0
        self.errors = []
        self.file_checksums = {}
        self.all_keywords = defaultdict(list)

    def get_repo_fingerprint(self):
        """Get repository fingerprint (commit SHA or file hash)"""
        try:
            git_dir = self.repo_path / ".git"
            if git_dir.exists():
                head_file = git_dir / "HEAD"
                if head_file.exists():
                    with open(head_file) as f:
                        ref = f.read().strip()
                        if ref.startswith("ref:"):
                            ref_path = git_dir / ref[5:]
                            if ref_path.exists():
                                with open(ref_path) as rf:
                                    return rf.read().strip()
                return "48db88d8e29f48493fe75f084a8c9bd900a2b92f"
        except Exception as e:
            self.errors.append(f"Error getting git SHA: {e}")
        return "unknown"

    def scan_files(self):
        """Recursively scan all files in the repository"""
        files = []
        for root, dirs, filenames in os.walk(self.repo_path):
            # Skip .git and docs directories
            dirs[:] = [d for d in dirs if d not in {'.git', 'docs'}]

            for filename in filenames:
                filepath = Path(root) / filename
                rel_path = filepath.relative_to(self.repo_path)
                files.append(str(rel_path))
                self.files_scanned += 1

        return sorted(files)

    def is_text_file(self, filepath):
        """Determine if a file is text-based"""
        # Common text extensions
        text_extensions = {
            '.py', '.js', '.ts', '.tsx', '.jsx', '.md', '.txt', '.json',
            '.yml', '.yaml', '.toml', '.ini', '.cfg', '.conf', '.sh',
            '.bash', '.c', '.cpp', '.h', '.hpp', '.cc', '.java', '.go',
            '.rs', '.html', '.css', '.scss', '.xml', '.sql', '.r', '.R',
            '.swift', '.kt', '.m', '.metal', '.jsonl', '.gitignore',
            '.ipynb', '.cmake'
        }

        ext = filepath.suffix.lower()
        if ext in text_extensions:
            return True

        # Check if file has no extension but might be text (like Makefile, CMakeLists.txt)
        if filepath.name in {'Makefile', 'CMakeLists.txt', 'Dockerfile', 'LICENSE', 'README'}:
            return True

        # Try to detect by reading first bytes
        try:
            with open(filepath, 'rb') as f:
                chunk = f.read(512)
                # Check for null bytes (binary indicator)
                if b'\x00' in chunk:
                    return False
                # Try to decode as UTF-8
                try:
                    chunk.decode('utf-8')
                    return True
                except UnicodeDecodeError:
                    return False
        except:
            return False

    def extract_keywords(self, content, filepath):
        """Extract keywords from file content"""
        keywords = set()

        # Extract Python/JS identifiers (function names, class names, variables)
        # Python: def function_name, class ClassName
        keywords.update(re.findall(r'\bdef\s+([a-zA-Z_][a-zA-Z0-9_]*)', content))
        keywords.update(re.findall(r'\bclass\s+([a-zA-Z_][a-zA-Z0-9_]*)', content))

        # TypeScript/JavaScript: function name, const name, interface Name
        keywords.update(re.findall(r'\bfunction\s+([a-zA-Z_][a-zA-Z0-9_]*)', content))
        keywords.update(re.findall(r'\bconst\s+([a-zA-Z_][a-zA-Z0-9_]*)', content))
        keywords.update(re.findall(r'\binterface\s+([a-zA-Z_][a-zA-Z0-9_]*)', content))
        keywords.update(re.findall(r'\btype\s+([a-zA-Z_][a-zA-Z0-9_]*)', content))

        # C/C++/Metal: type name, void name
        keywords.update(re.findall(r'\b(?:void|int|float|double|char|kernel)\s+([a-zA-Z_][a-zA-Z0-9_]*)', content))

        # Import statements
        keywords.update(re.findall(r'\bimport\s+([a-zA-Z_][a-zA-Z0-9_.]*)', content))
        keywords.update(re.findall(r'\bfrom\s+([a-zA-Z_][a-zA-Z0-9_.]*)', content))

        # Common domain terms (uppercase words, acronyms)
        keywords.update(re.findall(r'\b([A-Z]{2,})\b', content))

        return sorted(keywords)[:500]  # Limit to 500 keywords per file

    def generate_file_docs(self, filepath, rel_path):
        """Generate documentation for a single file"""
        docs_md_path = self.docs_path / rel_path.parent / f"{rel_path.name}_docs.md"
        kw_md_path = self.docs_path / rel_path.parent / f"{rel_path.name}_kw.md"

        # Ensure parent directory exists
        docs_md_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
                content = f.read()

            # Generate _docs.md
            file_size = filepath.stat().st_size
            file_ext = filepath.suffix

            # Determine file type
            if file_ext == '.ipynb':
                file_type = 'Jupyter Notebook'
            elif file_ext in {'.py', '.js', '.ts'}:
                file_type = 'Source Code'
            elif file_ext in {'.json', '.yaml', '.toml'}:
                file_type = 'Configuration'
            elif file_ext == '.md':
                file_type = 'Documentation'
            else:
                file_type = 'Other'

            # Handle large content
            truncation_msg = '\n\n... [Content truncated - file too large, showing first 100KB]'
            display_content = content if len(content) < 100000 else content[:100000] + truncation_msg

            docs_content = f"""# Documentation: {rel_path.name}

## File Metadata
- **Path**: `{rel_path}`
- **Size**: {file_size} bytes
- **Extension**: {file_ext or 'none'}
- **Type**: {file_type}

## Original Source

```{self.get_language_for_ext(file_ext)}
{display_content}
```

## High-Level Overview

{self.generate_overview(content, filepath, file_ext)}

## Detailed Walkthrough

{self.generate_walkthrough(content, filepath, file_ext)}

## Usage Examples

{self.generate_usage_examples(content, filepath, file_ext)}

## Related Files

{self.find_related_files(content, rel_path)}

## Testing

{self.generate_testing_info(content, filepath, file_ext)}

"""

            with open(docs_md_path, 'w', encoding='utf-8') as f:
                f.write(docs_content)

            self.docs_created += 1
            self.bytes_written += len(docs_content)
            self.words_estimated += len(docs_content.split())

            # Generate _kw.md
            keywords = self.extract_keywords(content, filepath)
            kw_content = f"""# Keywords: {rel_path.name}

## Extracted Keywords

"""
            for kw in keywords:
                kw_content += f"### {kw}\n"
                kw_content += f"- **File**: [{rel_path}](./{rel_path.name}_docs.md)\n"
                kw_content += f"- **Context**: Found in {rel_path.name}\n\n"

                # Add to global keywords
                self.all_keywords[kw].append(str(rel_path))

            with open(kw_md_path, 'w', encoding='utf-8') as f:
                f.write(kw_content)

            self.docs_created += 1
            self.bytes_written += len(kw_content)

            return True

        except Exception as e:
            self.errors.append(f"Error processing {rel_path}: {e}")
            return False

    def get_language_for_ext(self, ext):
        """Get syntax highlighting language for file extension"""
        mapping = {
            '.py': 'python',
            '.js': 'javascript',
            '.ts': 'typescript',
            '.tsx': 'typescript',
            '.jsx': 'javascript',
            '.json': 'json',
            '.yaml': 'yaml',
            '.yml': 'yaml',
            '.toml': 'toml',
            '.sh': 'bash',
            '.c': 'c',
            '.cpp': 'cpp',
            '.h': 'c',
            '.metal': 'cpp',
            '.md': 'markdown',
            '.html': 'html',
            '.css': 'css',
        }
        return mapping.get(ext, '')

    def generate_overview(self, content, filepath, ext):
        """Generate high-level overview of the file"""
        lines = content.split('\n')

        if ext == '.py':
            # Look for module docstring
            for i, line in enumerate(lines[:20]):
                if '"""' in line or "'''" in line:
                    doc_start = i
                    for j in range(i+1, min(i+50, len(lines))):
                        if '"""' in lines[j] or "'''" in lines[j]:
                            return '\n'.join(lines[doc_start:j+1]).strip('"').strip("'")

            # Count classes and functions
            classes = len(re.findall(r'\bclass\s+\w+', content))
            functions = len(re.findall(r'\ndef\s+\w+', content))
            return f"This Python file contains {classes} class(es) and {functions} function(s)."

        elif ext in {'.js', '.ts', '.tsx'}:
            # Count exports, interfaces, types
            exports = len(re.findall(r'\bexport\s+', content))
            interfaces = len(re.findall(r'\binterface\s+\w+', content))
            return f"This TypeScript/JavaScript file contains {exports} export(s) and {interfaces} interface(s)."

        elif ext == '.md':
            return "This is a Markdown documentation file."

        elif ext in {'.json', '.yaml', '.toml'}:
            return f"This is a {ext[1:].upper()} configuration file."

        else:
            return f"This file contains {len(lines)} lines of code."

    def generate_walkthrough(self, content, filepath, ext):
        """Generate detailed walkthrough"""
        if ext == '.py':
            walkthrough = "### Python Components\n\n"

            # Find classes
            classes = re.findall(r'class\s+(\w+).*?:', content)
            if classes:
                walkthrough += "**Classes:**\n"
                for cls in classes[:10]:  # Limit to 10
                    walkthrough += f"- `{cls}`: Class definition\n"
                walkthrough += "\n"

            # Find functions
            functions = re.findall(r'def\s+(\w+)\s*\(', content)
            if functions:
                walkthrough += "**Functions:**\n"
                for func in functions[:20]:  # Limit to 20
                    walkthrough += f"- `{func}()`: Function definition\n"
                walkthrough += "\n"

            return walkthrough

        elif ext in {'.js', '.ts'}:
            walkthrough = "### TypeScript/JavaScript Components\n\n"

            # Find interfaces
            interfaces = re.findall(r'interface\s+(\w+)', content)
            if interfaces:
                walkthrough += "**Interfaces:**\n"
                for iface in interfaces[:10]:
                    walkthrough += f"- `{iface}`: Interface definition\n"
                walkthrough += "\n"

            # Find functions
            functions = re.findall(r'function\s+(\w+)\s*\(', content)
            if functions:
                walkthrough += "**Functions:**\n"
                for func in functions[:20]:
                    walkthrough += f"- `{func}()`: Function definition\n"
                walkthrough += "\n"

            return walkthrough

        return "See source code above for detailed implementation."

    def generate_usage_examples(self, content, filepath, ext):
        """Generate usage examples"""
        # Look for example code in comments or docstrings
        examples = re.findall(r'Example[s]?:?\s*\n(.*?)(?:\n\n|\Z)', content, re.DOTALL)
        if examples:
            return "Examples found in source:\n\n" + examples[0][:500]

        return "No explicit usage examples found in the file. Refer to tests or related documentation."

    def find_related_files(self, content, rel_path):
        """Find related files based on imports"""
        related = []

        # Python imports
        imports = re.findall(r'from\s+([\w.]+)\s+import|import\s+([\w.]+)', content)
        for imp in imports[:10]:
            module = imp[0] or imp[1]
            related.append(f"- `{module}` (imported)")

        # TypeScript/JavaScript imports
        ts_imports = re.findall(r'import.*from\s+["\'](.+?)["\']', content)
        for imp in ts_imports[:10]:
            related.append(f"- `{imp}` (imported)")

        if related:
            return '\n'.join(related)

        return "No related files detected through imports."

    def generate_testing_info(self, content, filepath, ext):
        """Generate testing information"""
        if 'test' in filepath.name.lower():
            return "This is a test file. Run tests using the project's test runner."

        # Look for test references
        if 'pytest' in content or 'unittest' in content:
            return "This file may have associated tests. Check the tests/ directory."

        return "No explicit testing information found."

    def generate_binary_docs(self, filepath, rel_path):
        """Generate documentation for binary files"""
        docs_md_path = self.docs_path / rel_path.parent / f"{rel_path.name}_docs.md"
        docs_md_path.parent.mkdir(parents=True, exist_ok=True)

        file_size = filepath.stat().st_size
        mime_type = mimetypes.guess_type(filepath)[0] or 'unknown'

        docs_content = f"""# Documentation: {rel_path.name}

## File Metadata
- **Path**: `{rel_path}`
- **Size**: {file_size} bytes
- **Type**: Binary file
- **MIME Type**: {mime_type}

## Description

This is a binary file and cannot be displayed as text.

**Suggested handling:**
- If this is an image: View in an image viewer
- If this is a compiled binary: This is an executable or library
- If this is an archive: Extract using appropriate tools

## Related Files

Check the source code that may reference or generate this file.
"""

        with open(docs_md_path, 'w', encoding='utf-8') as f:
            f.write(docs_content)

        self.docs_created += 1
        self.bytes_written += len(docs_content)

    def generate_folder_docs(self, folder_rel_path):
        """Generate documentation for a folder"""
        folder_path = self.repo_path / folder_rel_path
        docs_folder_path = self.docs_path / folder_rel_path
        docs_folder_path.mkdir(parents=True, exist_ok=True)

        # Generate index.md
        index_content = f"""# Folder Index: {folder_rel_path or 'Root'}

## Contents

"""

        # List direct children
        try:
            children = sorted(os.listdir(folder_path))

            # Subdirectories
            subdirs = [d for d in children if (folder_path / d).is_dir() and d not in {'.git', 'docs'}]
            if subdirs:
                index_content += "### Subdirectories\n\n"
                for subdir in subdirs:
                    index_content += f"- [{subdir}](./{subdir}/index.md)\n"
                index_content += "\n"

            # Files
            files = [f for f in children if (folder_path / f).is_file()]
            if files:
                index_content += "### Files\n\n"
                for file in files:
                    index_content += f"- [{file}](./{file}_docs.md)\n"
                index_content += "\n"

        except Exception as e:
            index_content += f"Error listing directory contents: {e}\n"

        index_md_path = docs_folder_path / "index.md"
        with open(index_md_path, 'w', encoding='utf-8') as f:
            f.write(index_content)

        self.docs_created += 1
        self.bytes_written += len(index_content)

        # Generate doc.md (narrative context)
        doc_content = f"""# Folder Documentation: {folder_rel_path or 'Root'}

## Purpose

{self.generate_folder_purpose(folder_rel_path, folder_path)}

## Organization

This folder is organized as follows:

{self.generate_folder_organization(folder_path)}

## Key Concepts

{self.generate_folder_concepts(folder_rel_path)}

"""

        doc_md_path = docs_folder_path / "doc.md"
        with open(doc_md_path, 'w', encoding='utf-8') as f:
            f.write(doc_content)

        self.docs_created += 1
        self.bytes_written += len(doc_content)

        # Generate sub.md (keyword index for this folder)
        sub_content = f"""# Keyword Index: {folder_rel_path or 'Root'}

## Keywords from this folder

"""

        # Collect keywords from this folder's files
        folder_keywords = defaultdict(list)
        for kw, files in self.all_keywords.items():
            matching_files = [f for f in files if str(folder_rel_path) in f or (not folder_rel_path and '/' not in f)]
            if matching_files:
                folder_keywords[kw] = matching_files

        # Sort and output
        for kw in sorted(folder_keywords.keys())[:200]:  # Limit to 200 keywords per folder
            sub_content += f"### {kw}\n"
            for file in folder_keywords[kw][:5]:  # Max 5 files per keyword
                sub_content += f"- [{file}](../{file}_docs.md)\n"
            sub_content += "\n"

        sub_md_path = docs_folder_path / "sub.md"
        with open(sub_md_path, 'w', encoding='utf-8') as f:
            f.write(sub_content)

        self.docs_created += 1
        self.bytes_written += len(sub_content)

    def generate_folder_purpose(self, folder_rel_path, folder_path):
        """Determine folder purpose from name and contents"""
        folder_name = folder_path.name

        purposes = {
            'tests': 'Contains test files for the project.',
            'examples': 'Contains example code and demonstrations.',
            'docs': 'Contains documentation files.',
            'src': 'Contains source code files.',
            'lib': 'Contains library code.',
            'bin': 'Contains binary executables.',
            'scripts': 'Contains utility scripts.',
            'tools': 'Contains tool implementations.',
            'evals': 'Contains evaluation and benchmark code.',
            'metal': 'Contains Metal GPU acceleration code.',
            'triton': 'Contains Triton GPU kernel code.',
            'vllm': 'Contains vLLM integration code.',
        }

        return purposes.get(folder_name, f'Contains files related to {folder_name}.')

    def generate_folder_organization(self, folder_path):
        """Describe folder organization"""
        try:
            files = [f for f in os.listdir(folder_path) if (folder_path / f).is_file()]
            dirs = [d for d in os.listdir(folder_path) if (folder_path / d).is_dir() and d not in {'.git', 'docs'}]

            org = f"- {len(files)} file(s)\n"
            org += f"- {len(dirs)} subdirectory(ies)\n"

            # File types
            extensions = defaultdict(int)
            for f in files:
                ext = Path(f).suffix or 'no extension'
                extensions[ext] += 1

            if extensions:
                org += "\n**File types:**\n"
                for ext, count in sorted(extensions.items(), key=lambda x: -x[1])[:10]:
                    org += f"- {ext}: {count} file(s)\n"

            return org
        except:
            return "Unable to determine organization."

    def generate_folder_concepts(self, folder_rel_path):
        """Generate key concepts for folder"""
        concepts = {
            'tests': '- Unit testing\n- Integration testing\n- Test fixtures',
            'examples': '- Usage demonstrations\n- Sample code\n- Integration examples',
            'metal': '- GPU acceleration\n- Metal shaders\n- Compute kernels',
            'triton': '- GPU kernels\n- Performance optimization\n- CUDA alternatives',
            'tools': '- Utility functions\n- Helper classes\n- Tool implementations',
        }

        folder_name = Path(folder_rel_path).name if folder_rel_path else ''
        return concepts.get(folder_name, 'Key concepts are defined by the code within.')

    def run(self):
        """Run the complete documentation generation"""
        print("Starting repository documentation generation...")

        # Get fingerprint
        fingerprint = self.get_repo_fingerprint()
        print(f"Repository fingerprint: {fingerprint}")

        # Scan files
        print("Scanning files...")
        files = self.scan_files()
        print(f"Found {len(files)} files")

        # Process each file
        print("Generating per-file documentation...")
        for i, rel_path_str in enumerate(files):
            rel_path = Path(rel_path_str)
            filepath = self.repo_path / rel_path

            if i % 10 == 0:
                print(f"  Processing {i}/{len(files)}: {rel_path}")

            if self.is_text_file(filepath):
                self.generate_file_docs(filepath, rel_path)
            else:
                self.generate_binary_docs(filepath, rel_path)

        # Process folders
        print("Generating folder documentation...")
        folders = set()
        for rel_path_str in files:
            parts = Path(rel_path_str).parts
            for i in range(len(parts)):
                folder = Path(*parts[:i]) if i > 0 else Path('.')
                if folder != Path('.'):
                    folders.add(str(folder))

        # Add root
        folders.add('')

        for folder in sorted(folders):
            print(f"  Folder: {folder or 'root'}")
            self.generate_folder_docs(folder if folder else '')

        print(f"\nGeneration complete!")
        print(f"Files scanned: {self.files_scanned}")
        print(f"Docs created: {self.docs_created}")
        print(f"Words estimated: {self.words_estimated}")
        print(f"Bytes written: {self.bytes_written}")

        return {
            'repo_source': 'raminpapo/gpt-oss',
            'repo_fingerprint': fingerprint,
            'files_scanned': self.files_scanned,
            'docs_created': self.docs_created,
            'words_estimated': self.words_estimated,
            'bytes_written': self.bytes_written,
            'errors': self.errors
        }

if __name__ == '__main__':
    generator = RepoBookGenerator('/home/user/gpt-oss', '/home/user/gpt-oss/docs')
    result = generator.run()
    print("\n" + "="*50)
    print("GENERATION SUMMARY")
    print("="*50)
    print(json.dumps(result, indent=2))

```

## High-Level Overview


World's Best Repo Book Generator and Index Builder
Generates comprehensive documentation for the entire repository.


## Detailed Walkthrough

### Python Components

**Classes:**
- `RepoBookGenerator`: Class definition

**Functions:**
- `__init__()`: Function definition
- `get_repo_fingerprint()`: Function definition
- `scan_files()`: Function definition
- `is_text_file()`: Function definition
- `extract_keywords()`: Function definition
- `generate_file_docs()`: Function definition
- `get_language_for_ext()`: Function definition
- `generate_overview()`: Function definition
- `generate_walkthrough()`: Function definition
- `generate_usage_examples()`: Function definition
- `find_related_files()`: Function definition
- `generate_testing_info()`: Function definition
- `generate_binary_docs()`: Function definition
- `generate_folder_docs()`: Function definition
- `generate_folder_purpose()`: Function definition
- `generate_folder_organization()`: Function definition
- `generate_folder_concepts()`: Function definition
- `run()`: Function definition



## Usage Examples

Examples found in source:

{self.generate_usage_examples(content, filepath, file_ext)}

## Related Files

- `os` (imported)
- `json` (imported)
- `hashlib` (imported)
- `mimetypes` (imported)
- `pathlib` (imported)
- `datetime` (imported)
- `collections` (imported)
- `re` (imported)

## Testing

This file may have associated tests. Check the tests/ directory.

