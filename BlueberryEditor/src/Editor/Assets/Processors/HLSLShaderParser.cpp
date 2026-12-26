#include "HLSLShaderParser.h"

#include "Blueberry\Tools\FileHelper.h"
#include "Blueberry\Tools\StringHelper.h"
#include "Blueberry\Tools\CRCHelper.h"
#include "Editor\Assets\Processors\HLSLShaderProcessor.h"

#include <regex>
#include <cctype>

namespace Blueberry
{
	size_t SkipShaderTrivia(const String& text, size_t offset)
	{
		while (offset < text.length())
		{
			if (std::isspace(static_cast<unsigned char>(text[offset])))
			{
				++offset;
			}
			else if (text[offset] == '/' && offset + 1 < text.length() && text[offset + 1] == '/')
			{
				offset = text.find('\n', offset + 2);
				if (offset == String::npos)
				{
					return text.length();
				}
			}
			else if (text[offset] == '/' && offset + 1 < text.length() && text[offset + 1] == '*')
			{
				size_t end = text.find("*/", offset + 2);
				if (end == String::npos)
				{
					return text.length();
				}
				offset = end + 2;
			}
			else
			{
				break;
			}
		}
		return offset;
	}

	size_t FindMatchingBrace(const String& text, size_t openBrace)
	{
		int depth = 0;
		for (size_t i = openBrace; i < text.length(); ++i)
		{
			if (text[i] == '"' || text[i] == '\'')
			{
				const char quote = text[i++];
				while (i < text.length())
				{
					if (text[i] == '\\')
					{
						++i;
					}
					else if (text[i] == quote)
					{
						break;
					}
					++i;
				}
			}
			else if (text[i] == '/' && i + 1 < text.length() && text[i + 1] == '/')
			{
				i = text.find('\n', i + 2);
				if (i == String::npos)
				{
					return String::npos;
				}
			}
			else if (text[i] == '/' && i + 1 < text.length() && text[i + 1] == '*')
			{
				size_t end = text.find("*/", i + 2);
				if (end == String::npos)
				{
					return String::npos;
				}
				i = end + 1;
			}
			else if (text[i] == '{')
			{
				++depth;
			}
			else if (text[i] == '}' && --depth == 0)
			{
				return i;
			}
		}
		return String::npos;
	}

	List<String> FindPassBlocks(const String& shaderBlock)
	{
		List<String> passBlocks;
		int braceDepth = 0;
		for (size_t i = 0; i < shaderBlock.length(); ++i)
		{
			if (shaderBlock[i] == '"' || shaderBlock[i] == '\'')
			{
				const char quote = shaderBlock[i++];
				while (i < shaderBlock.length())
				{
					if (shaderBlock[i] == '\\')
					{
						++i;
					}
					else if (shaderBlock[i] == quote)
					{
						break;
					}
					++i;
				}
			}
			else if (shaderBlock[i] == '/' && i + 1 < shaderBlock.length() && shaderBlock[i + 1] == '/')
			{
				i = shaderBlock.find('\n', i + 2);
				if (i == String::npos)
				{
					break;
				}
			}
			else if (shaderBlock[i] == '/' && i + 1 < shaderBlock.length() && shaderBlock[i + 1] == '*')
			{
				size_t end = shaderBlock.find("*/", i + 2);
				if (end == String::npos)
				{
					break;
				}
				i = end + 1;
			}
			else if (shaderBlock[i] == '{')
			{
				++braceDepth;
			}
			else if (shaderBlock[i] == '}')
			{
				--braceDepth;
			}
			else if (braceDepth == 0 && i + 4 <= shaderBlock.length() && shaderBlock.compare(i, 4, "Pass") == 0 && (i == 0 || !(std::isalnum(static_cast<unsigned char>(shaderBlock[i - 1])) || shaderBlock[i - 1] == '_')) && (i + 4 == shaderBlock.length() || !(std::isalnum(static_cast<unsigned char>(shaderBlock[i + 4])) || shaderBlock[i + 4] == '_')))
			{
				size_t openBrace = SkipShaderTrivia(shaderBlock, i + 4);
				if (openBrace < shaderBlock.length() && shaderBlock[openBrace] == '{')
				{
					size_t closeBrace = FindMatchingBrace(shaderBlock, openBrace);
					if (closeBrace == String::npos)
					{
						break;
					}
					passBlocks.push_back(shaderBlock.substr(i, closeBrace - i + 1));
					i = closeBrace;
				}
			}
		}
		return passBlocks;
	}

	bool CheckBrackets(const String& text)
	{
		int counter = 0;
		for (size_t i = 0; i < text.length(); ++i)
		{
			if (text[i] == '{')
			{
				++counter;
			}
			else if (text[i] == '}')
			{
				--counter;
			}
		}
		return counter == 0;
	}

	bool ParseBlock(const String& text, const String& name, const String& begin, const String& end, String& result)
	{
		// Check brackets
		if (!CheckBrackets(text))
		{
			return false;
		}

		// Check name
		size_t offset = 0;
		if (name.length() > 0)
		{
			if ((offset = text.find(name, 0)) != String::npos)
			{
				offset += name.length();
			}
			else
			{
				return false;
			}
		}

		// Check begin
		if ((offset = text.find(begin, offset)) != String::npos)
		{
			offset += begin.length();
		}
		else
		{
			return false;
		}

		//Check end
		uint8_t counter = 1;
		size_t endOffset = offset;
		while (endOffset < text.length())
		{
			size_t nextBegin = text.find(begin, endOffset);
			size_t nextEnd = text.find(end, endOffset);
			
			if (nextBegin < nextEnd)
			{
				++counter;
				endOffset = nextBegin + begin.length();
			}
			else
			{
				--counter;
				endOffset = nextEnd + end.length();
			}
			if (counter == 0)
			{
				endOffset = nextEnd;
				break;
			}
		}

		if (counter == 0)
		{
			result = text.substr(offset, endOffset - offset);
			return true;
		}
		return false;
	}

	CullMode ParseCullMode(const std::string& name)
	{
		if (name == "Front")
		{
			return CullMode::Front;
		}
		else if (name == "Back")
		{
			return CullMode::Back;
		}
		else if (name == "None")
		{
			return CullMode::None;
		}
		return CullMode::None;
	}

	BlendMode ParseBlendMode(const std::string& name)
	{
		if (name == "None")
		{
			return BlendMode::None;
		}
		else if (name == "Zero")
		{
			return BlendMode::Zero;
		}
		else if (name == "One")
		{
			return BlendMode::One;
		}
		else if (name == "SrcColor")
		{
			return BlendMode::SrcColor;
		}
		else if (name == "OneMinusSrcColor")
		{
			return BlendMode::OneMinusSrcColor;
		}
		else if (name == "SrcAlpha")
		{
			return BlendMode::SrcAlpha;
		}
		else if (name == "OneMinusSrcAlpha")
		{
			return BlendMode::OneMinusSrcAlpha;
		}
		else if (name == "DstColor")
		{
			return BlendMode::DstColor;
		}
		else if (name == "OneMinusDstColor")
		{
			return BlendMode::OneMinusDstColor;
		}
		else if (name == "DstAlpha")
		{
			return BlendMode::DstAlpha;
		}
		else if (name == "OneMinusDstAlpha")
		{
			return BlendMode::OneMinusDstAlpha;
		}
		return BlendMode::One;
	}

	BlendOperation ParseBlendOperation(const std::string& name)
	{
		return BlendOperation::Add;
	}

	ZTest ParseZTest(const std::string& name)
	{
		if (name == "Never")
		{
			return ZTest::Never;
		}
		else if (name == "Less")
		{
			return ZTest::Less;
		}
		else if (name == "Equal")
		{
			return ZTest::Equal;
		}
		else if (name == "LessEqual")
		{
			return ZTest::LessEqual;
		}
		else if (name == "Greater")
		{
			return ZTest::Greater;
		}
		else if (name == "NotEqual")
		{
			return ZTest::NotEqual;
		}
		else if (name == "GreaterEqual")
		{
			return ZTest::GreaterEqual;
		}
		else if (name == "Always")
		{
			return ZTest::Always;
		}
		return ZTest::LessEqual;
	}

	ZWrite ParseZWrite(const std::string& name)
	{
		if (name == "Off")
		{
			return ZWrite::Off;
		}
		return ZWrite::On;
	}

	void ParseProperties(const String& propertiesBlock, ShaderData& data)
	{
		std::regex propertyRegex("([\\w-]+)\\s*([\\w-]+)\\s*[\\=]\\s*(.*)[\r?\n]");
		auto propertiesStart = std::sregex_iterator(propertiesBlock.begin(), propertiesBlock.end(), propertyRegex);
		auto propertiesEnd = std::sregex_iterator();

		List<PropertyData> properties;
		for (std::regex_iterator i = propertiesStart; i != propertiesEnd; ++i)
		{
			std::smatch match = *i;
			if (match.size() == 4)
			{
				std::string type = match[1];
				std::string name = match[2];
				std::string value = match[3];

				PropertyData property = {};
				property.SetName(name.data());

				if (type.rfind("Texture") != String::npos)
				{
					std::string defaultTextureName = value;
					defaultTextureName.erase(std::remove(defaultTextureName.begin(), defaultTextureName.end(), '\"'), defaultTextureName.end());
					property.SetType(PropertyData::PropertyType::Texture);
					property.SetDefaultTextureName(defaultTextureName.data());
					if (type == "Texture2D")
					{
						property.SetTextureDimension(TextureDimension::Texture2D);
					}
					else if (type == "TextureCube")
					{
						property.SetTextureDimension(TextureDimension::TextureCube);
					}
				}
				else if (type.rfind("Float") != String::npos)
				{
					property.SetType(PropertyData::PropertyType::Float);
					property.SetDefaultFloatValue(std::stof(value));
				}
				else if (type.rfind("Integer") != String::npos)
				{
					property.SetType(PropertyData::PropertyType::Integer);
					property.SetDefaultIntegerValue(std::stoi(value));
				}
				else
				{
					BB_ERROR("Can't parse property.");
				}
				properties.push_back(property);
			}
		}
		data.SetProperties(properties);
	}

	bool ParseParameterOverride(std::string& name)
	{
		if (name.front() == '[' && name.back() == ']')
		{
			name = name.substr(1, name.length() - 2);
			return true;
		}
		return false;
	}

	void SetShaderOverride(const std::string& name, ShaderOverride override, ShaderData& shaderData)
	{
		PropertyData* property = shaderData.GetProperty(String(name));
		if (property != nullptr)
		{
			property->SetShaderOverride(override);
		}
		else
		{
			BB_ERROR("Property " << name << " was not found.");
		}
	}

	void ParseRenderingParameters(const String& passBlock, PassData& passData, ShaderData& shaderData)
	{
		std::smatch match;
		std::regex nameRegex("Name\\s*\"([\\w-]+)\"[\r?\n]");
		if (std::regex_search(passBlock, match, nameRegex))
		{
			std::string name = match[1];
			passData.SetName(String(name));
		}

		std::regex cullRegex("Cull\\s*(\\[?[\\w-]+\\]?)[\r?\n]");
		if (std::regex_search(passBlock, match, cullRegex))
		{
			std::string name = match[1];
			passData.SetCullMode(ParseCullMode(name));
			if (ParseParameterOverride(name))
			{
				SetShaderOverride(name, ShaderOverride::CullMode, shaderData);
			}
		}
		
		std::regex blendLongRegex("Blend\\s(\\[?[\\w-]+\\]?)\\s(\\[?[\\w-]+\\]?)\\s(\\[?[\\w-]+\\]?)\\s(\\[?[\\w-]+\\]?)[\r?\n]");
		std::regex blendShortRegex("Blend\\s*(\\[?[\\w-]+\\]?)\\s*(\\[?[\\w-]+\\]?)[\r?\n]");
		if (std::regex_search(passBlock, match, blendLongRegex))
		{
			// SrcColor SrcAlpha DstColor DstAlpha
			std::string names[4] = { match[1], match[2], match[3], match[4] };
			passData.SetBlendSrc(ParseBlendMode(names[0]), ParseBlendMode(names[2]));
			if (ParseParameterOverride(names[0]))
			{
				SetShaderOverride(names[0], ShaderOverride::SrcBlendColor, shaderData);
			}
			if (ParseParameterOverride(names[2]))
			{
				SetShaderOverride(names[2], ShaderOverride::DstBlendColor, shaderData);
			}
			passData.SetBlendDst(ParseBlendMode(names[1]), ParseBlendMode(names[3]));
			if (ParseParameterOverride(names[1]))
			{
				SetShaderOverride(names[1], ShaderOverride::SrcBlendAlpha, shaderData);
			}
			if (ParseParameterOverride(names[3]))
			{
				SetShaderOverride(names[3], ShaderOverride::DstBlendAlpha, shaderData);
			}
		}
		else if (std::regex_search(passBlock, match, blendShortRegex))
		{
			std::string names[2] = { match[1], match[2] };
			passData.SetBlendSrc(ParseBlendMode(names[0]));
			if (ParseParameterOverride(names[0]))
			{
				SetShaderOverride(names[0], ShaderOverride::SrcBlendColor | ShaderOverride::SrcBlendAlpha, shaderData);
			}
			passData.SetBlendDst(ParseBlendMode(names[1]));
			if (ParseParameterOverride(names[1]))
			{
				SetShaderOverride(names[1], ShaderOverride::DstBlendColor | ShaderOverride::DstBlendAlpha, shaderData);
			}
		}

		std::regex blendOperationRegex("BlendOperation\\s*(\\[?[\\w-]+\\]?)[\r?\n]");
		if (std::regex_search(passBlock, match, blendOperationRegex))
		{
			std::string name = match[1];
			passData.SetBlendOperation(ParseBlendOperation(name));
			if (ParseParameterOverride(name))
			{
				SetShaderOverride(name, ShaderOverride::BlendOperation, shaderData);
			}
		}

		std::regex zTestRegex("ZTest\\s*(\\[?[\\w-]+\\]?)[\r?\n]");
		if (std::regex_search(passBlock, match, zTestRegex))
		{
			std::string name = match[1];
			passData.SetZTest(ParseZTest(name));
			if (ParseParameterOverride(name))
			{
				SetShaderOverride(name, ShaderOverride::ZTest, shaderData);
			}
		}

		std::regex zWriteRegex("ZWrite\\s*(\\[?[\\w-]+\\]?)[\r?\n]");
		if (std::regex_search(passBlock, match, zWriteRegex))
		{
			std::string name = match[1];
			passData.SetZWrite(ParseZWrite(name));
			if (ParseParameterOverride(name))
			{
				SetShaderOverride(name, ShaderOverride::ZWrite, shaderData);
			}
		}
	}

	void ParsePragmas(const String& codeBlock, PassData& passData, ShaderCompilationData::Pass& compilationPass)
	{
		// TODO do real preprocessing
		std::smatch match;
		std::regex vertexEntryPointRegex("#pragma\\s*vertex\\s*([\\w-]+)[\r?\n]");
		if (std::regex_search(codeBlock, match, vertexEntryPointRegex))
		{
			compilationPass.vertexEntryPoint = match[1].str();
		}

		std::regex geometryEntryPointRegex("#pragma\\s*geometry\\s*([\\w-]+)[\r?\n]");
		if (std::regex_search(codeBlock, match, geometryEntryPointRegex))
		{
			compilationPass.geometryEntryPoint = match[1].str();
		}

		std::regex fragmentEntryPointRegex("#pragma\\s*fragment\\s*([\\w-]+)[\r?\n]");
		if (std::regex_search(codeBlock, match, fragmentEntryPointRegex))
		{
			compilationPass.fragmentEntryPoint = match[1].str();
		}

		std::regex parameterRegex("#pragma\\s*keyword_([\\w-]+)\\s*(.*)");
		auto parametersStart = std::sregex_iterator(codeBlock.begin(), codeBlock.end(), parameterRegex);
		auto parametersEnd = std::sregex_iterator();

		for (std::regex_iterator i = parametersStart; i != parametersEnd; ++i)
		{
			std::smatch match = *i;
			std::string type = match[1];
			std::string keywords = match[2];

			if (type == "local_vertex")
			{
				StringHelper::Split(keywords.c_str(), ' ', compilationPass.vertexKeywords);
			}
			else if (type == "local_fragment")
			{
				StringHelper::Split(keywords.c_str(), ' ', compilationPass.fragmentKeywords);
			}
			else if (type == "global_vertex")
			{
				StringHelper::Split(keywords.c_str(), ' ', compilationPass.vertexKeywords);
			}
			else if (type == "global_fragment")
			{
				StringHelper::Split(keywords.c_str(), ' ', compilationPass.fragmentKeywords);
			}
		}
		passData.SetVertexKeywords(compilationPass.vertexKeywords);
		passData.SetFragmentKeywords(compilationPass.fragmentKeywords);
	}

	bool HLSLShaderParser::Parse(const String& path, ShaderData& shaderData, ShaderCompilationData& compilationData)
	{
		String shader = FileHelper::LoadText(path);

		String shaderBlock;
		if (ParseBlock(shader, "Shader", "{", "}", shaderBlock))
		{
			String propertiesBlock;
			if (ParseBlock(shaderBlock, "Properties", "{", "}", propertiesBlock))
			{
				ParseProperties(propertiesBlock, shaderData);
			}

			String includeBlock;
			ParseBlock(shaderBlock, "", "HLSLINCLUDE", "HLSLEND", includeBlock);

			for (const String& passBlock : FindPassBlocks(shaderBlock))
			{
				ShaderCompilationData::Pass compilationPass = {};
				PassData passData = {};

				String codeBlock;
				if (!ParseBlock(passBlock, "", "HLSLBEGIN", "HLSLEND", codeBlock))
				{
					return false;
				}

				ParseRenderingParameters(passBlock, passData, shaderData);
				ParsePragmas(codeBlock, passData, compilationPass);

				size_t offset = 0;
				while ((offset = codeBlock.find("#pragma")) != String::npos)
				{
					size_t end = codeBlock.find("\n", offset);
					codeBlock.replace(offset, end - offset, " ");
				}

				if (includeBlock.size() > 0)
				{
					String includeCopy = includeBlock;
					codeBlock = includeCopy.append(codeBlock);
				}

				compilationPass.shaderCode = codeBlock;
				compilationData.passes.push_back(compilationPass);
				compilationData.dataPasses.push_back(passData);
			}
			return true;
		}
		return false;
	}
}
